# BUG: WGSL shader returns early when the input coordinate is out of bounds, violating barrier uniformity and skipping valid output writes on rectangular matrices.
from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_TILE = 16
_BAD_WGSL = """
struct Dims { rows: u32, cols: u32, _pad0: u32, _pad1: u32 };
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> dims: Dims;
var<workgroup> tile: array<array<f32, 17>, 16>;
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let x_in = wid.x * 16u + lid.x;
    let y_in = wid.y * 16u + lid.y;
    if (y_in >= dims.rows || x_in >= dims.cols) {
        return;
    }
    tile[lid.y][lid.x] = src[y_in * dims.cols + x_in];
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
        raise ValueError("out of range")
    return int(row * (tile_dim + 1) + col)


def transpose_wgsl(x: np.ndarray, *, ctx: WGPUContext | None = None) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if arr.ndim != 2:
        raise ValueError("x must be 2-D")
    rows, cols = arr.shape
    if rows == 0 or cols == 0:
        return np.empty((cols, rows), dtype=np.float32)
    gpu_ctx = ctx if ctx is not None else get_context()
    (out,) = gpu_ctx.run_kernel(
        _BAD_WGSL,
        [arr],
        [((cols, rows), np.float32)],
        ((cols + _TILE - 1) // _TILE, (rows + _TILE - 1) // _TILE, 1),
        pack_u32(rows, cols),
    )
    return out
