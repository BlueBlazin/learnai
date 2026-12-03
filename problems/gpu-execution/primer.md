This module covers how modern GPUs execute parallel code and move bytes through their memory hierarchy. Eight standalone problems move from grid launch geometry and occupancy bounds to coalesced global memory access, bank-conflict-free shared memory, tree reductions, Blelloch prefix scans, hierarchical privatization, vectorized register tiling, and CUTLASS XOR swizzling. Every problem is self-contained and uses pure Python, NumPy, deterministic hardware-model analyzers (`learnai.kit.gpumodel`), and live WebGPU compute shaders (`learnai.kit.wgpukit`).

## 1. SIMT execution: threads, warps, workgroups, and grids

GPUs hide memory latency by keeping thousands of lightweight threads resident at once. Hardware schedules threads in lockstep groups called **warps** (32 threads on NVIDIA GPUs; called **subgroups** in WebGPU and **SIMD groups** on Apple silicon). A programmer organizes threads into a 1-D, 2-D, or 3-D **workgroup** (called a **thread block** in CUDA) that shares fast on-chip memory and can synchronize with a barrier. A launch **grid** tiles workgroups across the problem dimensions:

$$\text{grid}_i = \left\lceil \frac{\text{shape}_i}{\text{block}_i} \right\rceil = \frac{\text{shape}_i + \text{block}_i - 1}{\text{block}_i}.$$

When threads inside the same warp take different sides of an `if`/`else` branch, the hardware serializes both paths with active masks. This penalty is **warp divergence**. Structuring loops so entire warps stay active or inactive together removes divergence.

## 2. Occupancy and the roofline model

Each Streaming Multiprocessor (SM) holds a fixed pool of warps, blocks, 32-bit registers, and on-chip shared memory.

| hardware parameter | NVIDIA A100 (SM 8.0) | NVIDIA H100 (SM 9.0) |
|---|---|---|
| warp size | 32 threads | 32 threads |
| max warps / SM | 64 (2,048 threads) | 64 (2,048 threads) |
| max blocks / SM | 32 | 32 |
| 32-bit registers / SM | 65,536 | 65,536 |
| max registers / thread | 255 | 255 |
| shared memory / SM | 164 KB | 228 KB |
| peak FP32 / HBM bandwidth | 19.5 TFLOP/s / 2.0 TB/s | 67.0 TFLOP/s / 3.35 TB/s |

Each block consumes `warps_per_block = ceil(threads_per_block / warp_size)` warps, `warps_per_block * warp_size * regs_per_thread` registers, and `smem_bytes` of shared memory. Active blocks per SM equal the minimum of the warp, register, shared-memory, and hard block-count limits. **Occupancy** is `active_warps / max_warps_per_sm`.

The **Williams-Waterman-Patterson roofline model** predicts whether a kernel is bounded by memory bandwidth or arithmetic throughput. Given total floating-point operations $F$ and global bytes moved $B$, **arithmetic intensity** is $I = F / B$ (FLOP/byte) and the hardware **ridge point** is $I_{\text{ridge}} = P_{\text{peak}} / \text{BW}_{\text{peak}}$. Attainable performance is:

$$P_{\text{attainable}} = \min\!\left(P_{\text{peak}},\; I \cdot \text{BW}_{\text{peak}}\right).$$

Elementwise kernels ($I < 1$) and reductions ($I \approx 1\text{ to }4$) sit well below the ridge point and are **memory-bound**. Large tiled matrix multiplications sit above the ridge point and are **compute-bound**.

## 3. Global memory coalescing (128 B lines and 32 B sectors)

Global memory serves loads and stores in 128-byte L1 cache lines divided into four 32-byte L2 sectors. When 32 active threads each load a 4-byte `f32` (128 useful bytes), the number of distinct sectors touched determines effective memory bandwidth:

| warp access pattern (byte address for lane `t`) | 128 B lines | 32 B sectors | sector efficiency |
|---|---:|---:|---:|
| unit stride, aligned: `4 * t` | 1 | 4 | 100.0% |
| unit stride, shifted +4 B: `4 * t + 4` | 2 | 5 | 80.0% |
| stride 2: `8 * t` | 2 | 8 | 50.0% |
| stride 4: `16 * t` | 4 | 16 | 25.0% |
| stride 32 (column read): `128 * t` | 32 | 32 | 12.5% |

Converting **Array of Structures (AoS)** `(N, C)` layouts into **Structure of Arrays (SoA)** `(C, N)` layouts puts adjacent items for the same channel next to each other so every warp hits unit stride.

## 4. Shared memory: 32 banks, broadcast, `+1` padding, and XOR swizzling

On-chip shared memory (`var<workgroup>` in WGSL) is split into 32 parallel banks of 4-byte words. Word `w = byte_addr // 4` lives in bank `w % 32`.

- **Conflict-free (1-way):** all active threads in a warp map to distinct banks, completing in one cycle.
- **Broadcast:** multiple threads reading the exact same word `w` share one bank read with zero conflict.
- **N-way conflict:** `N` distinct words in the same bank serialize into `N` sequential cycles.

Reading down a column of a 32x32 `f32` tile hits stride 32, sending all 32 lanes to the same bank (32-way conflict). Two standard fixes restore 1-way access on both rows and columns:

- **`+1` padding:** declare `tile[32][33]` (or `tile[16][17]` for WebGPU-portable 16x16 tiles). In `tile[32][33]`, column stride becomes 33, so lane `t` hits bank `(33 * t + c) % 32 = (t + c) % 32`, giving strictly 1-way access across a full 32-thread warp at a 3% memory overhead. In `tile[16][17]`, column stride 17 gives 1-way access per 16-thread half-warp and 2-way across a 32-thread warp spanning two rows (down from 8-way without padding).
- **CUTLASS/CuTe XOR swizzling:** map logical `(row, col)` to physical column `col ^ row` (generalized by `Swizzle<B, M, S>`). Because XOR is a bijection on rows and columns, both accesses are conflict-free with zero wasted padding bytes.

## 5. Parallel primitives: tree reductions, Blelloch scan, and privatization

- **Sequential tree reduction:** halve the active thread range from `block_size // 2` down to `1` (`if (lid < s) { sdata[lid] += sdata[lid + s]; }`). Active lanes read contiguous words (zero bank conflicts) and entire warps retire cleanly without divergence until `s < 32`. Adding two or more global elements into registers before storing to `sdata` avoids launching half-idle workgroups.
- **Blelloch prefix sum (exclusive scan):** an up-sweep reduction phase, a root-clear step (`temp[n - 1] = 0`), and a down-sweep distribution phase compute a prefix sum in $O(n)$ total work and $O(\log n)$ depth. Indexing shared memory at `idx + (idx >> 5)` eliminates power-of-two bank conflicts.
- **Hierarchical reductions and privatization:** reducing arrays larger than one workgroup requires either a two-pass reduction (workgroup partial sums reduced in a second launch) or workgroup privatization (reduce in shared memory first, then issue one global atomic add per workgroup rather than one per thread).

## 6. Writing WGSL compute shaders with `wgpukit`

Problems with `requires = "webgpu"` run live WGSL shaders through `learnai.kit.wgpukit`, which compiles and caches pipelines, binds storage and uniform buffers by position, and counts dispatches:

```python
import numpy as np
from learnai.kit.wgpukit import get_context, pack_u32

WGSL = """
struct Params { n: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < params.n) {
        dst[gid.x] = src[gid.x] * 2.0;
    }
}
"""

ctx = get_context()
(out,) = ctx.run_kernel(WGSL, [x], [(x.shape, np.float32)], ((n + 63) // 64, 1, 1), pack_u32(n))
```

Keep four verified WGSL and `naga` rules in mind:

1. **Uniform struct 16-byte padding:** `naga` rejects `array<u32, 4>` inside `var<uniform>` because uniform array stride must be a multiple of 16 bytes. Use flat scalar fields padded to 16 bytes (such as `rows: u32, cols: u32, _p0: u32, _p1: u32`) or `array<vec4<u32>, N>`. `pack_u32` and `pack_uniforms` automatically zero-pad payloads to 16-byte multiples.
2. **Uniform control flow for `workgroupBarrier()`:** WGSL rejects `workgroupBarrier()` inside any branch that depends on thread IDs (such as `if (idx < n) { ... workgroupBarrier(); }`). Guard loads and stores individually so every thread in the workgroup executes every barrier.
3. **Portable WebGPU limits:** stay within 256 invocations per workgroup (`(16, 16, 1)` or `(256, 1, 1)`), 16 KB of `var<workgroup>` storage, 8 storage buffer bindings, and 65,535 workgroups per axis.
4. **Context argument:** always dispatch through the passed `ctx` (falling back to `get_context()` when `ctx is None`) so the judge can count GPU dispatches accurately.

## 7. The problems

| order | problem | hardware | what you build |
|---|---|---|---|
| 10 | `gpu-thread-indexing` | CPU | grid geometry, SM occupancy bounds, and roofline classification |
| 20 | `gpu-memory-coalescing` | WebGPU | AoS-to-SoA layout conversion, coalescing address traces, and a coalesced WGSL kernel |
| 30 | `gpu-shared-transpose` | WebGPU | `+1`-padded tile indexing and a shared-memory tiled WGSL matrix transpose |
| 40 | `gpu-tree-reduction` | WebGPU | conflict-free reduction traces and a sequential-addressing WGSL workgroup sum |
| 50 | `gpu-prefix-scan` | WebGPU | work-efficient Blelloch exclusive and inclusive prefix sum in WGSL |
| 60 | `gpu-hierarchical-reduction` | WebGPU | two-pass multi-workgroup reduction and privatized atomic reduction |
| 70 | `gpu-register-tiling` | WebGPU | thread-coarsened `vec4<f32>` register-tiled WGSL compute kernel |
| 80 | `gpu-bank-swizzle` | CPU | CUTLASS/CuTe XOR swizzle mapping for zero-padding conflict-free tiles |
