## The idea

Shared-memory tiling (`16x16`) moves the bottleneck from global memory to shared-memory bandwidth: every FMA still issues two shared-memory loads. **2-D register blocking** breaks that bottleneck by coarsening each thread to compute a `4x4` output patch held in registers:

1. **Block and thread hierarchy (`64x64x16` with `16x16` threads):** Each workgroup covers a `64x64` output tile (`BM = 64, BN = 64`) and steps along `K` in slabs of `BK = 16`. With 256 threads per workgroup, thread `(lid.x, lid.y)` owns rows `wid.y * 64 + lid.y * 4 + 0..3` and columns `wid.x * 64 + lid.x * 4 + 0..3`, storing its 16 partial sums in four `vec4<f32>` registers (`c0, c1, c2, c3`).
2. **Cooperative 128-bit loads:** Both `tile_a` (`64 x 16`) and `tile_b` (`16 x 64`) contain 1,024 floats = 256 `vec4<f32>` vectors. Thread `tid = lid.y * 16 + lid.x` loads one `vec4<f32>` of `A` and one `vec4<f32>` of `B` per `K`-slab, achieving full coalescing and 128-bit transactions on 4-aligned shapes (`K % 4 == 0` and `N % 4 == 0`).
3. **4x4 outer-product register reuse:** For each inner `k` in `0..15`, a thread reads 4 scalars from `tile_a` and one `vec4<f32>` from `tile_b` (8 shared-memory words) and performs 16 FMAs (`32` FLOPs). Shared-memory reads per FMA drop 4x (from `2.0` down to `0.5`), and global loads per output drop another 4x.
4. **General unaligned fallback:** When `K` or `N` is not divisible by 4, a companion shader uses the same `64x64x16` tile geometry and four `vec4<f32>` register accumulators while performing per-element bounds-checked loads and stores with zero padding.

## Reference solution (Python)

```python
import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_BM = 64
_BN = 64

_REG_GEMM_VEC4_WGSL = """
struct Dims { m: u32, k: u32, n: u32, _pad: u32 };
@group(0) @binding(0) var<storage, read> a_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> b_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> c_buf: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> dims: Dims;

var<workgroup> tile_a: array<vec4<f32>, 256>;
var<workgroup> tile_b: array<vec4<f32>, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.y * 16u + lid.x;
    let block_row = wid.y * 64u;
    let block_col4 = wid.x * 16u;
    let k4_total = dims.k / 4u;
    let n4_total = dims.n / 4u;

    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);

    let a_row_l = tid / 4u;
    let a_col4_l = tid % 4u;
    let b_row_l = tid / 16u;
    let b_col4_l = tid % 16u;

    let num_tiles = (dims.k + 15u) / 16u;
    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let gr_a = block_row + a_row_l;
        let gc4_a = t * 4u + a_col4_l;
        if (gr_a < dims.m && gc4_a < k4_total) {
            tile_a[a_row_l * 4u + a_col4_l] = a_buf[gr_a * k4_total + gc4_a];
        } else {
            tile_a[a_row_l * 4u + a_col4_l] = vec4<f32>(0.0);
        }

        let gr_b = t * 16u + b_row_l;
        let gc4_b = block_col4 + b_col4_l;
        if (gr_b < dims.k && gc4_b < n4_total) {
            tile_b[b_row_l * 16u + b_col4_l] = b_buf[gr_b * n4_total + gc4_b];
        } else {
            tile_b[b_row_l * 16u + b_col4_l] = vec4<f32>(0.0);
        }
        workgroupBarrier();

        let tr = lid.y * 4u;
        let tc4 = lid.x;
        for (var k4: u32 = 0u; k4 < 4u; k4 = k4 + 1u) {
            let a0 = tile_a[(tr + 0u) * 4u + k4];
            let a1 = tile_a[(tr + 1u) * 4u + k4];
            let a2 = tile_a[(tr + 2u) * 4u + k4];
            let a3 = tile_a[(tr + 3u) * 4u + k4];
            let kb = k4 * 4u;
            let b0 = tile_b[(kb + 0u) * 16u + tc4];
            let b1 = tile_b[(kb + 1u) * 16u + tc4];
            let b2 = tile_b[(kb + 2u) * 16u + tc4];
            let b3 = tile_b[(kb + 3u) * 16u + tc4];

            c0 = fma(vec4<f32>(a0.x), b0, c0);
            c0 = fma(vec4<f32>(a0.y), b1, c0);
            c0 = fma(vec4<f32>(a0.z), b2, c0);
            c0 = fma(vec4<f32>(a0.w), b3, c0);

            c1 = fma(vec4<f32>(a1.x), b0, c1);
            c1 = fma(vec4<f32>(a1.y), b1, c1);
            c1 = fma(vec4<f32>(a1.z), b2, c1);
            c1 = fma(vec4<f32>(a1.w), b3, c1);

            c2 = fma(vec4<f32>(a2.x), b0, c2);
            c2 = fma(vec4<f32>(a2.y), b1, c2);
            c2 = fma(vec4<f32>(a2.z), b2, c2);
            c2 = fma(vec4<f32>(a2.w), b3, c2);

            c3 = fma(vec4<f32>(a3.x), b0, c3);
            c3 = fma(vec4<f32>(a3.y), b1, c3);
            c3 = fma(vec4<f32>(a3.z), b2, c3);
            c3 = fma(vec4<f32>(a3.w), b3, c3);
        }
        workgroupBarrier();
    }

    let out_r = block_row + lid.y * 4u;
    let out_c4 = block_col4 + lid.x;
    if (out_c4 < n4_total) {
        if (out_r + 0u < dims.m) { c_buf[(out_r + 0u) * n4_total + out_c4] = c0; }
        if (out_r + 1u < dims.m) { c_buf[(out_r + 1u) * n4_total + out_c4] = c1; }
        if (out_r + 2u < dims.m) { c_buf[(out_r + 2u) * n4_total + out_c4] = c2; }
        if (out_r + 3u < dims.m) { c_buf[(out_r + 3u) * n4_total + out_c4] = c3; }
    }
}
"""
```

*(See `reference/python.py` for the companion scalar-IO general shader used when `K % 4 != 0` or `N % 4 != 0`.)*

## Common mistakes

- **Falling back to `16x16` tiled GEMM without register blocking.** Launches 16x more workgroups and runs more than 5x slower on `1024x1024x1024`.
- **Sequentially looping over `16x16` sub-tiles inside a `64x64` workgroup without holding `4x4` outputs in registers.** Matches the `(ceil(N/64), ceil(M/64))` grid and numerics, but reloads `A` and `B` repeatedly across `K` and fails the `3.0x` speed bound.
- **Omitting `else { tile = 0.0; }` when loading `tile_a` and `tile_b`.** Leaves stale data from previous `K`-slabs in shared memory on non-multiple shapes like `65x35x70`.
- **Missing per-row or per-column bounds checks when writing `c0..c3`.** Writing all 4 rows or all 4 columns unconditionally corrupts adjacent rows or out-of-bounds memory on shapes where `M` or `N` is not a multiple of 4.
- **Using `16` instead of `64` in `reg_gemm_grid`.** Launches 16x too many workgroups and fails both the CPU grid test and the GPU grid check.

## Complexity

`reg_gemm_grid` runs in $O(1)$ time. `register_gemm_wgsl` performs $2MNK$ FLOPs in one dispatch using 8 KB of shared memory per workgroup (`tile_a` + `tile_b`) and 16 float32 accumulator registers per thread, reducing global memory reads to $\frac{1}{32}MNK$ floats and shared-memory reads to $0.5 MNK$ floats.

## In the wild

This `BM=64, BN=64, BK=16, TM=4, TN=4` outer-product register-blocking hierarchy is the core design of Simon Boehm's CUDA Matmul Kernels 5 and 6 (*2D Blocktiling + Vectorized `float4` Loads*) and WebGPU SGEMM kernels in `llama.cpp`, `mlc-llm`, and ONNX Runtime Web. On Apple M1 Max at `1024x1024x1024`, the vectorized `vec4<f32>` kernel reaches 1.32-1.57 TFLOP/s (~1.37-1.63 ms), roughly 5-7x faster than `16x16` shared-memory tiled GEMM.
