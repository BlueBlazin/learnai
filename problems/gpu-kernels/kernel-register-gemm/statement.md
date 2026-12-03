Implement register-blocked workgroup grid sizing (`reg_gemm_grid`) and a 2-D `4x4` register-blocked, `vec4<f32>`-vectorized WGSL matrix multiplication kernel (`register_gemm_wgsl`). Having each thread in a `16x16` workgroup compute a `4x4` output sub-tile cuts shared-memory reads per FMA by 4x and reaches several times the throughput of a `16x16` tiled GEMM.

## Specification

```python
import numpy as np
from learnai.kit.wgpukit import WGPUContext

def reg_gemm_grid(m: int, n: int, bm: int = 64, bn: int = 64) -> tuple[int, int, int]: ...

def register_gemm_wgsl(
    a: np.ndarray,
    b: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray: ...
```

### 1. `reg_gemm_grid(m, n, bm=64, bn=64)`

Given output row count `m >= 0`, column count `n >= 0`, and workgroup output block tile sizes `bm > 0` (rows per workgroup) and `bn > 0` (columns per workgroup), return the 3-tuple `(wg_x, wg_y, 1)` of WebGPU workgroups:

$$\text{wg}_x = \left\lceil \frac{n}{b_n} \right\rceil, \qquad \text{wg}_y = \left\lceil \frac{m}{b_m} \right\rceil.$$

- If `m == 0` or `n == 0`, return `(0, 0, 1)`.
- Raise `ValueError` if `m < 0`, `n < 0`, `bm <= 0`, or `bn <= 0`.

### 2. `register_gemm_wgsl(a, b, *, ctx=None)`

Compute the float32 matrix product $C = A B$ on the GPU for 2-D input matrices `a` of shape `(M, K)` and `b` of shape `(K, N)`, returning a C-contiguous float32 array of shape `(M, N)`:

$$C_{r, c} = \sum_{k=0}^{K-1} A_{r, k} \, B_{k, c}.$$

Use a single 2-D thread-coarsened WGSL compute shader with output block size `BM = 64`, `BN = 64`, inner slab `BK = 16`, and `@workgroup_size(16, 16, 1)`:

- Launch the 2-D workgroup grid `reg_gemm_grid(M, N, bm=64, bn=64)` so each workgroup computes a `64x64` output tile (`4x4` outputs per thread across 256 threads).
- Stage a `64x16` slab of `A` and a `16x64` slab of `B` into `var<workgroup>` shared memory (8 KB total, within WebGPU's 16 KB portable limit), zero-padding out-of-bounds coordinates on non-multiple shapes.
- Hold each thread's `4x4` output sub-tile in four `vec4<f32>` register accumulators (`c0, c1, c2, c3`).
- Inside each `K`-slab, perform outer-product FMA updates (`fma(vec4<f32>(a_i), b_vec, c_i)`) across `k = 0..15`, bracketed by two uniform `workgroupBarrier()` calls.
- When `K % 4 == 0` and `N % 4 == 0`, use `array<vec4<f32>>` storage buffers for 128-bit vectorized global loads and stores; handle arbitrary unaligned `(M, K, N)` shapes cleanly with bounds-checked loads and stores.

Validation and edge behavior:

- Raise `ValueError` if `a` or `b` is not 2-D, or if `a.shape[1] != b.shape[0]`.
- If `M == 0` or `N == 0`, return an empty float32 array of shape `(M, N)` with zero GPU dispatches.
- If `K == 0`, return a zero-filled float32 array of shape `(M, N)` with zero GPU dispatches.
- Dispatch through `ctx` (falling back to `get_context()` when `ctx is None`) using **exactly 1 GPU dispatch** and **1 readback**.

## Mental model

In a `16x16` shared-memory GEMM (`kernel-tiled-gemm`), each thread computes 1 output element, so every FMA requires 2 shared-memory reads (`tile_a[lid.y, k]` and `tile_b[k, lid.x]`). Shared-memory load bandwidth and loop overhead cap throughput far below peak FP32 FLOP/s.

2-D register blocking adds a second tiling level inside each thread's register file. Each of the 256 threads computes a `4x4` patch of 16 outputs held in four `vec4<f32>` registers. At each inner step `k`, the thread loads 4 values from `tile_a` and 4 values (`vec4<f32>`) from `tile_b` (8 shared-memory reads total), then forms their `4x4` outer product (16 FMAs = 32 FLOPs).

| kernel | workgroup tile | outputs / thread | shared reads per 16 FMAs | global reads per output |
|---|---|---:|---:|---:|
| `16x16` shared tiled | `16 x 16 x 16` | `1` | `32` | `K / 8` |
| `64x64x16` 2-D `4x4` register-blocked | `64 x 64 x 16` | `16` | `8` (4x fewer) | `K / 32` (4x fewer) |

Cooperative loading of `64x16 = 1024` floats of `A` and `16x64 = 1024` floats of `B` maps cleanly onto 256 threads: every thread loads 4 floats (one `vec4<f32>` when aligned) of `A` and 4 floats (one `vec4<f32>` when aligned) of `B` per `K`-slab.

> [!TIP]
> On shapes where `K % 4 == 0` and `N % 4 == 0`, declaring `@binding(0) var<storage, read> a_buf: array<vec4<f32>>` (and the same for `b_buf` and `c_buf`) lets `wgpukit` pass the exact same uploaded float32 buffers while WGSL issues native 128-bit `vec4<f32>` loads and stores with zero extra copies.

> [!CHECK Why does a `64x64x16` workgroup tile stay within WebGPU's 16 KB portable shared-memory limit?]
> `tile_a` holds `64 * 16 = 1,024` floats (4,096 bytes) and `tile_b` holds `16 * 64 = 1,024` floats (4,096 bytes), totaling 8,192 bytes (8 KB), half of the 16 KB portable limit.

## Toolkit

- `gpu_ctx = ctx if ctx is not None else get_context()` gets the active `WGPUContext`.
- `pack_u32(m, k, n)` creates a 16-byte-aligned uniform buffer matching `struct Dims { m: u32, k: u32, n: u32, _pad: u32 };`.
- `gpu_ctx.run_kernel(wgsl, inputs=[arr_a, arr_b], output_specs=[((m, n), np.float32)], workgroups=wg, uniforms=pack_u32(m, k, n))` uploads `A` and `B`, allocates `C`, dispatches once, and reads `C` back.
- A float32 `WGPUBuffer` with `K % 4 == 0` can be bound directly to a WGSL `array<vec4<f32>>` storage declaration because both share identical contiguous IEEE-754 byte layouts.

## Example

```python
import numpy as np

reg_gemm_grid(0, 64)       # (0, 0, 1)
reg_gemm_grid(4, 4)        # (1, 1, 1)
reg_gemm_grid(65, 195)     # (4, 2, 1): ceil(195/64) = 4 cols, ceil(65/64) = 2 rows
reg_gemm_grid(1024, 512)   # (8, 16, 1)

a = np.array(
    [[ 1.0,  2.0, 0.0, -1.0],
     [ 0.0,  1.0, 3.0,  2.0],
     [ 2.0, -1.0, 1.0,  0.0],
     [-1.0,  0.0, 2.0,  1.0]],
    dtype=np.float32,
)
b = np.array(
    [[2.0,  0.0,  1.0, -1.0],
     [1.0,  3.0,  0.0,  2.0],
     [0.0, -1.0,  2.0,  1.0],
     [1.0,  1.0, -1.0,  0.0]],
    dtype=np.float32,
)
register_gemm_wgsl(a, b)
# array([[ 3.,  5.,  2.,  3.],
#        [ 3.,  2.,  4.,  5.],
#        [ 3., -4.,  4., -3.],
#        [-1., -1.,  2.,  3.]], dtype=float32)
```

## Constraints

- `reg_gemm_grid` is verified on CPU for exact grid sizing and `ValueError` validation.
- `register_gemm_wgsl` runs on WebGPU (`requires = "webgpu"`), must match `torch.matmul` to `rtol = 1e-4` and `atol = 1e-4` on both aligned shapes (`64^3` up to `1024^3`) and non-multiple shapes (`1x1x1`, `17x23x35`, `65x35x70`, `130x50x195`), and must use **exactly 1 GPU dispatch**, **1 readback**, `var<workgroup>`, `workgroupBarrier()`, `vec4<f32>`, and workgroup grid `(ceil(N / 64), ceil(M / 64))`.
- On pre-uploaded `1024x1024x1024` GPU buffers, `register_gemm_wgsl` must run within `3.0x` of the reference vectorized register-blocked kernel (`slowdown <= 3.0x`), which rejects `16x16` tiled GEMM kernels (more than `5x` slower).

## Why this matters

Every high-performance SGEMM and half-precision GEMM kernel in cuBLAS, CUTLASS, Metal Performance Shaders, and WebGPU inference engines relies on 2-D register blocking (`BM x BN x BK` shared tiles with `TM x TN` per-thread register accumulators) plus 128-bit vectorized loads to reach compute-bound hardware throughput.
