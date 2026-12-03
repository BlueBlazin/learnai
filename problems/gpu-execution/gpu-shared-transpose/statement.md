Implement `+1`-padded shared-memory tile indexing (`shared_tile_word_index`) and a `16x16` shared-memory tiled matrix transpose kernel in WGSL (`transpose_wgsl`). Staging each tile through padded workgroup memory keeps both global reads and global writes coalesced while eliminating shared-memory bank conflicts.

## Specification

```python
import numpy as np
from learnai.kit.wgpukit import WGPUContext

def shared_tile_word_index(row: int, col: int, tile_dim: int = 32) -> int: ...

def transpose_wgsl(
    x: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray: ...
```

### 1. `shared_tile_word_index(row, col, tile_dim=32)`

Given logical 2-D tile coordinates `(row, col)` with `0 <= row < tile_dim` and `0 <= col < tile_dim` (`tile_dim > 0`), return the linear 4-byte word index inside a `+1`-padded shared-memory tile of width `tile_dim + 1`:

$$\text{word\_index}(\text{row}, \text{col}) = \text{row} \cdot (\text{tile\_dim} + 1) + \text{col}.$$

Raise `ValueError` if `tile_dim <= 0`, `row` is outside `[0, tile_dim)`, or `col` is outside `[0, tile_dim)`.

### 2. `transpose_wgsl(x, *, ctx=None)`

Transpose a 2-D float32 matrix `x` of shape `(M, N)` into a contiguous float32 matrix of shape `(N, M)` on the GPU using a `16x16` `var<workgroup>` tiled WGSL compute shader with `+1` column padding (`array<array<f32, 17>, 16>` or flat `array<f32, 272>`).

Handle arbitrary non-multiple dimensions `(M, N)` cleanly:

- Launch a 2-D workgroup grid `(ceil(N / 16), ceil(M / 16), 1)` with `@workgroup_size(16, 16, 1)`.
- Load `src[y_in * N + x_in]` into `tile[lid.y][lid.x]` when `y_in < M && x_in < N`, where `x_in = wid.x * 16 + lid.x` and `y_in = wid.y * 16 + lid.y`.
- Synchronize with `workgroupBarrier()` in **uniform control flow** (outside any bounds `if` statement).
- Write `tile[lid.x][lid.y]` to `dst[y_out * M + x_out]` when `y_out < N && x_out < M`, where `x_out = wid.y * 16 + lid.x` and `y_out = wid.x * 16 + lid.y`.

Raise `ValueError` if `x` is not 2-D. If `M == 0` or `N == 0`, return an empty float32 array of shape `(N, M)` with zero GPU dispatches. Dispatch through the passed `ctx` (falling back to `get_context()` when `ctx is None`) using **exactly 1 GPU dispatch** and **1 readback**.

## Mental model

A naive transpose reads rows coalesced (`src[row * N + col]`) but writes down columns (`dst[col * M + row]`), striding across global memory. Staging a square tile in `var<workgroup>` fixes global coalescing on both sides, because `lid.x` is the innermost index for both `src` reads and `dst` writes.

Inside shared memory, 32 banks hold consecutive 4-byte words (`bank = word_index % 32`). For warp lane `t` in `0..31`:

| `32x32` tile layout | row access `(r, 0..31)` | column access `(0..31, c)` | bank conflict degree |
|---|---|---|---|
| unpadded `tile[32][32]` | `(32 * r + t) % 32 = t` (32 banks) | `(32 * t + c) % 32 = c` (1 bank) | 32-way conflict |
| `+1` padded `tile[32][33]` | `(33 * r + t) % 32` (32 banks) | `(33 * t + c) % 32 = (t + c) % 32` (32 banks) | 1-way (conflict-free) |

`tile[32][33]` is strictly 1-way across a full 32-thread warp. In the WebGPU-portable `16x16` shader (`@workgroup_size(16, 16, 1)` stays within the 256-invocation limit), `tile[16][17]` is 1-way per 16-thread half-warp and 2-way across a 32-thread warp spanning two rows (down from 8-way without padding).

> [!WARNING]
> Never return early or place `workgroupBarrier()` inside a thread-dependent bounds check like `if (y_in >= dims.rows || x_in >= dims.cols) { return; }`. On edge tiles of rectangular matrices, a thread whose input coordinate is out of bounds can still own a valid output coordinate `(x_out, y_out)`, and non-uniform barriers violate WGSL uniformity rules. Guard the load and store independently so every thread reaches `workgroupBarrier()`.

> [!CHECK Why are the output coordinates `x_out = wid.y * 16 + lid.x` and `y_out = wid.x * 16 + lid.y` instead of swapping `lid.x` and `lid.y`?]
> Swapping `wid.x` and `wid.y` moves the tile to its transposed position in `dst`, while keeping `lid.x` along the contiguous output column axis (`x_out`) ensures adjacent threads write consecutive addresses in `dst` and read the transposed slot `tile[lid.x][lid.y]` from shared memory.

## Toolkit

- `gpu_ctx = ctx if ctx is not None else get_context()` retrieves the active `WGPUContext`.
- `pack_u32(rows, cols)` packs a 16-byte-aligned uniform buffer matching `struct Dims { rows: u32, cols: u32, _pad0: u32, _pad1: u32 };`.
- `gpu_ctx.run_kernel(wgsl, inputs=[arr], output_specs=[((cols, rows), np.float32)], workgroups=(wg_x, wg_y, 1), uniforms=pack_u32(rows, cols))` binds `src` (`@binding(0)`), `dst` (`@binding(1)`), and `dims` (`@binding(2)`), dispatches once, reads back, and frees temporary GPU buffers.
- In WGSL, declare workgroup-shared padded storage at module scope with `var<workgroup> tile: array<array<f32, 17>, 16>;`, and take `@builtin(workgroup_id) wid: vec3<u32>` and `@builtin(local_invocation_id) lid: vec3<u32>` as entry-point arguments.

## Example

```python
import numpy as np

shared_tile_word_index(0, 0, tile_dim=32)   # 0
shared_tile_word_index(1, 0, tile_dim=32)   # 33 (bank 1 instead of bank 0)
shared_tile_word_index(2, 5, tile_dim=16)   # 39

x = np.array(
    [[1.0, 2.0, 3.0, 4.0],
     [5.0, 6.0, 7.0, 8.0],
     [9.0, 10.0, 11.0, 12.0]],
    dtype=np.float32,
)
transpose_wgsl(x)
# array([[ 1.,  5.,  9.],
#        [ 2.,  6., 10.],
#        [ 3.,  7., 11.],
#        [ 4.,  8., 12.]], dtype=float32)
```

## Constraints

- `shared_tile_word_index` is verified on CPU with `BankConflictAnalyzer` for `1`-way (zero) bank conflicts across all rows and columns of `32x32` and `16x16` tiles, within compact padded size `tile_dim * (tile_dim + 1)`.
- `transpose_wgsl` runs on WebGPU (`requires = "webgpu"`), is checked to `rtol = 1e-6` and `atol = 1e-6` across rectangular and non-multiple shapes up to `1024x1024`, and must use **exactly 1 dispatch** and **1 readback** for non-empty inputs.
- On `1024x1024`, `transpose_wgsl` must run within `3.0x` of the reference GPU tiled implementation (`slowdown <= 3.0x`).

## Why this matters

Matrix transposes and layout permutations appear inside attention Q/K/V projections, backward weight gradients, and tensor core tile staging. Staging tiles through `+1`-padded shared memory is the foundational pattern behind tiled GEMM, FlashAttention SRAM staging, and high-bandwidth data movement kernels across CUDA, Metal, and WebGPU.
