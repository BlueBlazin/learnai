## The idea

Single-token LLM decoding multiplies a 1-D activation vector `x` by large weight matrices `W`, making memory bandwidth the sole bottleneck. Packing eight 4-bit unsigned codes into each `uint32` word shrinks the weight matrix by 8x relative to FP32, and unpacking in registers keeps that bandwidth reduction all the way into the ALU:

1. **Little-endian nibble packing (`pack_int4_weights`):** Reshaping `(N, K)` into `(N, K // 8, 8)` as `np.uint32` and OR-ing `reshaped[:, :, i] << (4 * i)` for `i = 0..7` matches the standard MLX / `bit-packing` layout and safely handles bit 31 when `code >= 8` in nibble `7`.
2. **Coalesced packed-word sweep (`quantized_gemv_wgsl`):** Launching `workgroups = (N, 1, 1)` with `@workgroup_size(256, 1, 1)` assigns one workgroup to each output row `row = wid.x`. Threads stride over packed `u32` words (`w_idx = tid; w_idx < K / 8; w_idx += 256u`), so adjacent threads issue coalesced 32-bit reads. Because `group_size` is a multiple of 8, all 8 nibbles in one word share a single group index `g = (w_idx * 8) / group_size`, so `scale` and `bias` are loaded once per 8 weights.
3. **In-register dequantization and shared-memory reduction:** Each nibble is unpacked via `f32((word >> (4u * shift)) & 0xFu)` and multiplied by `x[k_base + shift]` into a register accumulator `acc`. After the word loop, a sequential-addressing tree reduction in `var<workgroup> ssum: array<f32, 256>` sums all 256 thread accumulators into `ssum[0]`, and thread `0` writes `y_out[row]`.

## Reference solution (Python)

```python
import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_QUANTIZED_GEMV_WGSL = """
struct Params {
    N: u32,
    K: u32,
    group_size: u32,
    num_groups: u32,
};

@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> w_packed: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read> biases: array<f32>;
@group(0) @binding(4) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

var<workgroup> ssum: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    if (row >= params.N) { return; }
    let tid = lid.x;
    let num_words = params.K / 8u;
    let row_word_base = row * num_words;
    let row_group_base = row * params.num_groups;

    var acc: f32 = 0.0;
    for (var w_idx: u32 = tid; w_idx < num_words; w_idx = w_idx + 256u) {
        let word = w_packed[row_word_base + w_idx];
        let k_base = w_idx * 8u;
        let g = k_base / params.group_size;
        let sc = scales[row_group_base + g];
        let bi = biases[row_group_base + g];
        for (var shift: u32 = 0u; shift < 8u; shift = shift + 1u) {
            let code = f32((word >> (4u * shift)) & 0xFu);
            acc = acc + x_in[k_base + shift] * (code * sc + bi);
        }
    }

    ssum[tid] = acc;
    workgroupBarrier();

    var s: u32 = 128u;
    loop {
        if (s == 0u) { break; }
        if (tid < s) { ssum[tid] = ssum[tid] + ssum[tid + s]; }
        workgroupBarrier();
        s = s >> 1u;
    }

    if (tid == 0u) {
        y_out[row] = ssum[0];
    }
}
"""
```

## Common mistakes

- **Allocating a dequantized float32 weight buffer on GPU.** Uses 2 dispatches and allocates `N * K * 4` bytes, defeating the entire bandwidth and memory benefit of 4-bit quantization.
- **Unpacking nibbles in big-endian order (`7 - shift`).** Silently permutes every block of 8 weights and produces corrupted outputs.
- **Omitting the affine `biases` term.** Computes `code * scale` instead of `code * scale + bias`, failing whenever `biases` is non-zero.
- **Indexing groups by word index (`w_idx / group_size`) instead of column index (`(w_idx * 8) / group_size`).** Applies the wrong scale and bias to 7 of every 8 groups.
- **Reversing nibble order in `pack_int4_weights`.** Breaks the little-endian packing contract checked on CPU.
- **Computing the matvec on CPU in NumPy.** Fails GPU dispatch, shared-memory shader, and readback checks.

## Complexity

`pack_int4_weights` runs in $O(N K)$ time with vectorized bit shifts. `quantized_gemv_wgsl` reads $N K / 2 + 8 N K / G + 4 K$ bytes of global memory (versus $4 N K$ bytes for FP32 weights), runs in $O(\lceil K / 2048 \rceil + \log 256)$ depth per output row, and uses 1 KB of workgroup shared memory.

## In the wild

Apple MLX (`mx.quantized_matmul`), Marlin, AWQ, and llama.cpp all rely on fused register-level 4-bit unpacking kernels during autoregressive token generation so memory bandwidth stays proportional to compressed weight size rather than float32 weight size.
