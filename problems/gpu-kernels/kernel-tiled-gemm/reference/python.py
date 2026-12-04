from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_TILE = 16

_TILED_GEMM_WGSL = """
struct Dims {
    m: u32,
    k: u32,
    n: u32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read> a_buf: array<f32>;
@group(0) @binding(1) var<storage, read> b_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> c_buf: array<f32>;
@group(0) @binding(3) var<uniform> dims: Dims;

var<workgroup> tile_a: array<f32, 256>;
var<workgroup> tile_b: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row: u32 = wid.y * 16u + lid.y;
    let col: u32 = wid.x * 16u + lid.x;

    var acc: f32 = 0.0;
    let num_tiles: u32 = (dims.k + 15u) / 16u;

    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let a_col: u32 = t * 16u + lid.x;
        let b_row: u32 = t * 16u + lid.y;

        if (row < dims.m && a_col < dims.k) {
            tile_a[lid.y * 16u + lid.x] = a_buf[row * dims.k + a_col];
        } else {
            tile_a[lid.y * 16u + lid.x] = 0.0;
        }
        if (b_row < dims.k && col < dims.n) {
            tile_b[lid.y * 16u + lid.x] = b_buf[b_row * dims.n + col];
        } else {
            tile_b[lid.y * 16u + lid.x] = 0.0;
        }

        workgroupBarrier();

        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            acc = fma(tile_a[lid.y * 16u + i], tile_b[i * 16u + lid.x], acc);
        }

        workgroupBarrier();
    }

    if (row < dims.m && col < dims.n) {
        c_buf[row * dims.n + col] = acc;
    }
}
"""


def tiled_gemm_grid(m: int, n: int, tile: int = 16) -> tuple[int, int, int]:
    """Return the 2-D WebGPU workgroup grid ``(wg_x, wg_y, 1)`` for an ``(m, n)`` output."""
    if m < 0 or n < 0:
        raise ValueError(f"matrix dimensions must be non-negative, got m={m}, n={n}")
    if tile <= 0:
        raise ValueError(f"tile must be positive, got {tile}")
    if m == 0 or n == 0:
        return (0, 0, 1)
    wg_x = (n + tile - 1) // tile
    wg_y = (m + tile - 1) // tile
    return (int(wg_x), int(wg_y), 1)


def tiled_gemm_wgsl(
    a: np.ndarray,
    b: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    """Compute ``C = A @ B`` on GPU using a ``16x16`` shared-memory tiled WGSL kernel."""
    arr_a = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    arr_b = np.ascontiguousarray(np.asarray(b, dtype=np.float32))
    if arr_a.ndim != 2 or arr_b.ndim != 2:
        raise ValueError(f"a and b must be 2-D, got shapes {arr_a.shape} and {arr_b.shape}")
    m, k_a = arr_a.shape
    k_b, n = arr_b.shape
    if k_a != k_b:
        raise ValueError(f"inner dimensions must match, got {arr_a.shape} and {arr_b.shape}")
    if m == 0 or n == 0:
        return np.empty((m, n), dtype=np.float32)
    if k_a == 0:
        return np.zeros((m, n), dtype=np.float32)

    gpu_ctx = ctx if ctx is not None else get_context()
    wg = tiled_gemm_grid(m, n, tile=_TILE)
    (out,) = gpu_ctx.run_kernel(
        _TILED_GEMM_WGSL,
        inputs=[arr_a, arr_b],
        output_specs=[((m, n), np.float32)],
        workgroups=wg,
        uniforms=pack_u32(m, k_a, n),
    )
    return out
