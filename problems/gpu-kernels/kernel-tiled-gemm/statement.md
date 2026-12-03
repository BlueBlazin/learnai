Implement 2-D tiled workgroup grid sizing (`tiled_gemm_grid`) and a `16x16` shared-memory tiled matrix multiplication kernel in WGSL (`tiled_gemm_wgsl`). Staging tiles of both operands in `var<workgroup>` shared memory reduces global memory traffic by 16x while handling arbitrary non-multiple matrix shapes safely.

## Specification

```python
import numpy as np
from learnai.kit.wgpukit import WGPUContext

def tiled_gemm_grid(m: int, n: int, tile: int = 16) -> tuple[int, int, int]: ...

def tiled_gemm_wgsl(
    a: np.ndarray,
    b: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray: ...
```

### 1. `tiled_gemm_grid(m, n, tile=16)`

Given output matrix row count `m >= 0`, column count `n >= 0`, and square tile dimension `tile > 0`, return the 3-tuple `(wg_x, wg_y, 1)` of WebGPU workgroups needed to cover an `(m, n)` output matrix where axis `x` spans columns (`n`) and axis `y` spans rows (`m`):

$$\text{wg}_x = \left\lceil \frac{n}{\text{tile}} \right\rceil, \qquad \text{wg}_y = \left\lceil \frac{m}{\text{tile}} \right\rceil.$$

- If `m == 0` or `n == 0`, return `(0, 0, 1)`.
- Raise `ValueError` if `m < 0`, `n < 0`, or `tile <= 0`.

### 2. `tiled_gemm_wgsl(a, b, *, ctx=None)`

Compute the float32 matrix product $C = A B$ on the GPU for 2-D input matrices `a` of shape `(M, K)` and `b` of shape `(K, N)`, returning a C-contiguous float32 array of shape `(M, N)`:

$$C_{r, c} = \sum_{k=0}^{K-1} A_{r, k} \, B_{k, c}.$$

Use a single `16x16` shared-memory tiled WGSL compute shader:

- Launch `@workgroup_size(16, 16, 1)` over the 2-D grid `tiled_gemm_grid(M, N, tile=16)`, where each thread owns one output element `(row, col) = (wid.y * 16 + lid.y, wid.x * 16 + lid.x)`.
- Step across the shared inner dimension `K` in `num_tiles = ceil(K / 16)` tiles.
- On each tile step `t`, load `tile_a[lid.y, lid.x] = A[row, t * 16 + lid.x]` (or `0.0` if out of bounds) and `tile_b[lid.y, lid.x] = B[t * 16 + lid.y, col]` (or `0.0` if out of bounds) into `var<workgroup>` shared memory.
- Call `workgroupBarrier()` in **uniform control flow**, accumulate the 16-element partial dot product from `tile_a` and `tile_b`, and call a second uniform `workgroupBarrier()` before the next tile overwrites shared memory.
- After all tiles finish, write the accumulator to `C[row * N + col]` if `row < M && col < N`.

Validation and edge behavior:

- Raise `ValueError` if `a` or `b` is not 2-D, or if `a.shape[1] != b.shape[0]`.
- If `M == 0` or `N == 0`, return an empty float32 array of shape `(M, N)` with zero GPU dispatches.
- If `K == 0`, return a zero-filled float32 array of shape `(M, N)` with zero GPU dispatches.
- Dispatch through `ctx` (falling back to `get_context()` when `ctx is None`) using **exactly 1 GPU dispatch** and **1 readback**.

## Mental model

A naive GEMM kernel computes each output `C[row, col]` by reading `K` floats from row `row` of `A` and `K` floats from column `col` of `B` straight from global memory. Across `M * N` outputs, it performs `2 * M * N * K` FLOPs while reading `8 * M * N * K` bytes (`0.25` FLOP/byte), stalling on memory bandwidth.

Tiling partitions the `K` loop into chunks of `T = 16`. All 256 threads in a workgroup cooperatively load one `16x16` tile of `A` and one `16x16` tile of `B` into fast on-chip `var<workgroup>` memory (`2 * 256 = 512` floats). Every thread then performs 16 FMAs (`32` FLOPs) from shared memory, reusing each loaded float 16 times across the workgroup.

| kernel | global floats loaded per `16x16` output tile | global reads per FMA | arithmetic intensity |
|---|---:|---:|---:|
| Naive global GEMM | `512 * K` | `2.00` | `0.25` FLOP/byte |
| `16x16` shared-memory tiled GEMM | `32 * K` | `0.125` | `4.00` FLOP/byte |

> [!WARNING]
> Every tile load must write `0.0` into shared memory when a thread's coordinate falls outside `(M, K)` or `(K, N)`. Leaving out the `else` zero assignment keeps stale values from the previous `K` tile in shared memory and corrupts edge outputs on non-multiple shapes like `17x23x35`.

> [!CHECK Why does the inner `t` loop require a second `workgroupBarrier()` after the 16-step multiply-accumulate loop?]
> Without the second barrier, fast warps can advance to tile `t + 1` and overwrite `tile_a` or `tile_b` while slower warps in the same workgroup are still reading tile `t`.

## Toolkit

- `gpu_ctx = ctx if ctx is not None else get_context()` gets the active `WGPUContext`.
- `pack_u32(m, k, n)` creates a 16-byte-aligned uniform buffer matching `struct Dims { m: u32, k: u32, n: u32, _pad: u32 };`.
- `gpu_ctx.run_kernel(wgsl, inputs=[arr_a, arr_b], output_specs=[((m, n), np.float32)], workgroups=wg, uniforms=pack_u32(m, k, n))` uploads `A` (`@binding(0)`) and `B` (`@binding(1)`), allocates `C` (`@binding(2)`), binds uniforms (`@binding(3)`), dispatches once, reads `C` back, and frees temporary GPU buffers.
- Keep `workgroupBarrier()` outside any branch that depends on `wid`, `lid`, `row`, or `col` so WGSL static uniformity validation succeeds.

## Example

```python
import numpy as np

tiled_gemm_grid(0, 16)     # (0, 0, 1)
tiled_gemm_grid(2, 4)      # (1, 1, 1)
tiled_gemm_grid(17, 35)    # (3, 2, 1): ceil(35/16) = 3 cols, ceil(17/16) = 2 rows
tiled_gemm_grid(65, 129)   # (9, 5, 1)

a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
b = np.array(
    [[1.0, 0.0, 2.0, -1.0],
     [0.0, 1.0, 1.0, 2.0],
     [2.0, -1.0, 0.0, 1.0]],
    dtype=np.float32,
)
tiled_gemm_wgsl(a, b)
# array([[ 7., -1.,  4.,  6.],
#        [16., -1., 13., 12.]], dtype=float32)
```

## Constraints

- `tiled_gemm_grid` is verified on CPU for exact grid geometry and `ValueError` validation.
- `tiled_gemm_wgsl` runs on WebGPU (`requires = "webgpu"`), must match `torch.matmul` to `rtol = 1e-4` and `atol = 1e-4` across shapes from `(1, 1, 1)` up to `(512, 512, 512)` including non-multiples of 16, and must use **exactly 1 GPU dispatch**, **1 readback**, `var<workgroup>` shared memory, `workgroupBarrier()`, and workgroup grid `(ceil(N / 16), ceil(M / 16))`.
- On pre-uploaded `512x512x512` GPU buffers, the tiled shader must run within `2.5x` of the reference tiled kernel (`slowdown <= 2.5x`).

## Why this matters

Matrix multiplication dominates training and prefill compute in every transformer layer: QKV projections, output projections, and MLP up/down projections are all GEMMs. Tiling through on-chip SRAM with explicit barrier synchronization and clean boundary masking is the first step toward production BLAS and Tensor Core kernels.
