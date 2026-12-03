# BUG: Only row 0 of threads (lid.y == 0) computes all 16 output rows serially after loading shared tiles, passing numerics and structural checks but running >4x slower.
from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_TILE = 16

_UNDERPARALLEL_WGSL = """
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

var<workgroup> tile_a: array<f32, 272>;
var<workgroup> tile_b: array<f32, 272>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.y * 16u + lid.y;
    let col = wid.x * 16u + lid.x;
    let lidx = lid.y * 17u + lid.x;
    let num_tiles = (dims.k + 15u) / 16u;

    var accs: array<f32, 16>;
    for (var r: u32 = 0u; r < 16u; r = r + 1u) {
        accs[r] = 0.0;
    }

    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let a_col = t * 16u + lid.x;
        let b_row = t * 16u + lid.y;
        var va: f32 = 0.0;
        if (row < dims.m && a_col < dims.k) {
            va = a_buf[row * dims.k + a_col];
        }
        var vb: f32 = 0.0;
        if (b_row < dims.k && col < dims.n) {
            vb = b_buf[b_row * dims.n + col];
        }
        tile_a[lidx] = va;
        tile_b[lidx] = vb;

        workgroupBarrier();

        if (lid.y == 0u) {
            for (var r: u32 = 0u; r < 16u; r = r + 1u) {
                var s: f32 = accs[r];
                for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                    s = fma(tile_a[r * 17u + i], tile_b[i * 17u + lid.x], s);
                }
                accs[r] = s;
            }
        }

        workgroupBarrier();
    }

    if (lid.y == 0u && col < dims.n) {
        for (var r: u32 = 0u; r < 16u; r = r + 1u) {
            let gr = wid.y * 16u + r;
            if (gr < dims.m) {
                c_buf[gr * dims.n + col] = accs[r];
            }
        }
    }
}
"""


def tiled_gemm_grid(m: int, n: int, tile: int = 16) -> tuple[int, int, int]:
    if m < 0 or n < 0:
        raise ValueError(f"matrix dimensions must be non-negative, got m={m}, n={n}")
    if tile <= 0:
        raise ValueError(f"tile must be positive, got {tile}")
    if m == 0 or n == 0:
        return (0, 0, 1)
    return ((n + tile - 1) // tile, (m + tile - 1) // tile, 1)


def tiled_gemm_wgsl(
    a: np.ndarray,
    b: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    arr_a = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    arr_b = np.ascontiguousarray(np.asarray(b, dtype=np.float32))
    if arr_a.ndim != 2 or arr_b.ndim != 2:
        raise ValueError("a and b must be 2-D")
    m, k_a = arr_a.shape
    k_b, n = arr_b.shape
    if k_a != k_b:
        raise ValueError("inner dimensions must match")
    if m == 0 or n == 0:
        return np.empty((m, n), dtype=np.float32)
    if k_a == 0:
        return np.zeros((m, n), dtype=np.float32)

    gpu_ctx = ctx if ctx is not None else get_context()
    wg = tiled_gemm_grid(m, n, tile=_TILE)
    (out,) = gpu_ctx.run_kernel(
        _UNDERPARALLEL_WGSL,
        inputs=[arr_a, arr_b],
        output_specs=[((m, n), np.float32)],
        workgroups=wg,
        uniforms=pack_u32(m, k_a, n),
    )
    return out
