## The idea

A high-bandwidth GPU matrix transpose solves two hardware bottlenecks at once:

1. **Global memory coalescing on both reads and writes.** If thread `(x, y)` reads `src[y * N + x]` and writes directly to `dst[x * M + y]`, adjacent threads along `lid.x` write at stride `M` instead of stride `1`. By loading a `16x16` block into `var<workgroup>` (`tile[lid.y][lid.x]`), calling `workgroupBarrier()`, and then remapping output coordinates to `x_out = wid.y * 16 + lid.x`, `y_out = wid.x * 16 + lid.y` while reading `tile[lid.x][lid.y]`, adjacent threads along `lid.x` perform unit-stride coalesced global reads AND unit-stride coalesced global writes.
2. **Eliminating shared-memory bank conflicts with `+1` padding.** On a 32-bank, 4-byte-word shared memory, reading `tile[lid.x][lid.y]` down a column of an unpadded `32x32` tile strides by 32 words, sending all 32 lanes to the same bank (32-way serialization). Widening each row by 1 word to stride `tile_dim + 1` makes `tile[32][33]` column stride equal `33 ≡ 1 (mod 32)`, so `(33 * t + c) % 32 = (t + c) % 32` is strictly 1-way across a full 32-thread warp at a 3.1% memory cost. For the WebGPU-portable `16x16` tile (`tile[16][17]`), column stride 17 is 1-way per 16-thread half-warp and 2-way across a 32-thread warp spanning two rows (down from 8-way without padding).
3. **Uniform barrier discipline for non-multiple shapes.** Edge tiles on matrices like `17x35` or `129x257` contain threads whose global indices exceed `(M, N)`. Guarding only the load and store statements keeps `workgroupBarrier()` in uniform control flow, satisfying WGSL's static uniformity check and preventing deadlocks on real hardware.

## Reference solution (Python)

```python
import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_TILE = 16

_TRANSPOSE_WGSL = """
struct Dims {
    rows: u32,
    cols: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> dims: Dims;

var<workgroup> tile: array<array<f32, 17>, 16>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let x_in = wid.x * 16u + lid.x;
    let y_in = wid.y * 16u + lid.y;
    if (y_in < dims.rows && x_in < dims.cols) {
        tile[lid.y][lid.x] = src[y_in * dims.cols + x_in];
    }
    workgroupBarrier();
    let x_out = wid.y * 16u + lid.x;
    let y_out = wid.x * 16u + lid.y;
    if (y_out < dims.cols && x_out < dims.rows) {
        dst[y_out * dims.rows + x_out] = tile[lid.x][lid.y];
    }
}
"""


def shared_tile_word_index(row: int, col: int, tile_dim: int = 32) -> int:
    if tile_dim <= 0 or not (0 <= row < tile_dim) or not (0 <= col < tile_dim):
        raise ValueError("row, col, or tile_dim out of range")
    return int(row * (tile_dim + 1) + col)


def transpose_wgsl(x: np.ndarray, *, ctx: WGPUContext | None = None) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if arr.ndim != 2:
        raise ValueError(f"x must be 2-D, got shape {arr.shape}")
    rows, cols = arr.shape
    if rows == 0 or cols == 0:
        return np.empty((cols, rows), dtype=np.float32)

    gpu_ctx = ctx if ctx is not None else get_context()
    wg_x = (cols + _TILE - 1) // _TILE
    wg_y = (rows + _TILE - 1) // _TILE
    (out,) = gpu_ctx.run_kernel(
        _TRANSPOSE_WGSL,
        inputs=[arr],
        output_specs=[((cols, rows), np.float32)],
        workgroups=(wg_x, wg_y, 1),
        uniforms=pack_u32(rows, cols),
    )
    return out
```

## Common mistakes

- **Unpadded tile indexing (`row * tile_dim + col`).** Produces 32-way bank conflicts on a 32x32 tile and 8-way conflicts on a 16x16 tile during column reads.
- **Not swapping `wid.x` and `wid.y` on output.** Writing to `(wid.x * 16 + lid.x, wid.y * 16 + lid.y)` transposes each 16x16 tile in place rather than moving tiles across the diagonal, passing on single-tile matrices (`3x4`) and failing on multi-tile matrices (`17x35`, `32x32`).
- **Swapped output bounds (`y_out < dims.rows && x_out < dims.cols`).** Output has shape `(cols, rows)`, so `y_out` bounds against `dims.cols` and `x_out` bounds against `dims.rows`. Swapping them passes on square matrices and corrupts rectangular ones.
- **Returning early before `workgroupBarrier()` when input coordinates are out of bounds.** Writing `if (y_in >= dims.rows || x_in >= dims.cols) { return; }` violates barrier uniformity (risking deadlocks or validation failures) and silently skips writing valid transposed elements on rectangular edge tiles where `(x_out, y_out)` is in bounds even though `(x_in, y_in)` was not.
- **Under-parallelized single-workgroup kernel.** Running a single workgroup loop over the matrix passes numeric and single-dispatch checks but runs an order of magnitude slower than the tiled 2-D grid.
- **Bypassing the GPU with `x.T`.** Leaves `dispatches == 0` and fails the dispatch cost check.

## Complexity

`shared_tile_word_index` runs in $O(1)$ time. `transpose_wgsl` performs $O(MN)$ parallel work across one GPU dispatch using $O(T^2)$ workgroup shared memory per `16x16` block (1,088 bytes with `+1` padding).

## In the wild

Greg Ruetsch and Paulius Micikevicius (2009), *"Optimizing Matrix Transpose in CUDA"*, and Mark Harris (2013), *"An Efficient Matrix Transpose in CUDA C/C++"*, popularized the `+1` shared-memory padding trick as the canonical demonstration of coalescing plus bank-conflict elimination. Modern Tensor Core libraries (CUTLASS and CuTe) generalize this pattern to zero-padding XOR swizzling (`gpu-bank-swizzle`) so rows stay 16-byte aligned for vectorized loads.
