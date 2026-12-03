from __future__ import annotations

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

// +1 column padding (stride 17): 1-way per 16-thread half-warp (2-way across a 32-thread warp spanning two rows, down from 8-way).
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

    // Uniform control flow: every thread in the workgroup reaches the barrier.
    workgroupBarrier();

    let x_out = wid.y * 16u + lid.x;
    let y_out = wid.x * 16u + lid.y;
    if (y_out < dims.cols && x_out < dims.rows) {
        dst[y_out * dims.rows + x_out] = tile[lid.x][lid.y];
    }
}
"""


def shared_tile_word_index(row: int, col: int, tile_dim: int = 32) -> int:
    """Return the linear 4-byte word index in a ``+1``-padded shared-memory tile."""
    if tile_dim <= 0:
        raise ValueError(f"tile_dim must be positive, got {tile_dim}")
    if not (0 <= row < tile_dim):
        raise ValueError(f"row must be in [0, {tile_dim}), got {row}")
    if not (0 <= col < tile_dim):
        raise ValueError(f"col must be in [0, {tile_dim}), got {col}")
    return int(row * (tile_dim + 1) + col)


def transpose_wgsl(
    x: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    """Transpose a 2-D float32 matrix on GPU using a ``16x16`` ``+1``-padded WGSL tile."""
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
