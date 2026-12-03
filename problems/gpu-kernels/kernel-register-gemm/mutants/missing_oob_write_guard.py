# BUG: Omits column bounds checks on the 4-element epilogue writes, overflowing into the next output row when N is not a multiple of 4.
from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_MISSING_WRITE_GUARD_WGSL = """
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

var<workgroup> tile_a: array<f32, 1024>;
var<workgroup> tile_b: array<f32, 1024>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.y * 16u + lid.x;
    let block_row = wid.y * 64u;
    let block_col = wid.x * 64u;

    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);

    let a_row_l = tid / 4u;
    let a_col_l = (tid % 4u) * 4u;
    let b_row_l = tid / 16u;
    let b_col_l = (tid % 16u) * 4u;

    let num_tiles = (dims.k + 15u) / 16u;
    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let k0 = t * 16u;
        let gr_a = block_row + a_row_l;
        let base_a = a_row_l * 16u + a_col_l;
        for (var j: u32 = 0u; j < 4u; j = j + 1u) {
            let gc_a = k0 + a_col_l + j;
            if (gr_a < dims.m && gc_a < dims.k) {
                tile_a[base_a + j] = a_buf[gr_a * dims.k + gc_a];
            } else {
                tile_a[base_a + j] = 0.0;
            }
        }
        let gr_b = k0 + b_row_l;
        let base_b = b_row_l * 64u + b_col_l;
        for (var j: u32 = 0u; j < 4u; j = j + 1u) {
            let gc_b = block_col + b_col_l + j;
            if (gr_b < dims.k && gc_b < dims.n) {
                tile_b[base_b + j] = b_buf[gr_b * dims.n + gc_b];
            } else {
                tile_b[base_b + j] = 0.0;
            }
        }
        workgroupBarrier();

        let tr = lid.y * 4u;
        let tc = lid.x * 4u;
        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            let b_off = k * 64u + tc;
            let bv = vec4<f32>(
                tile_b[b_off],
                tile_b[b_off + 1u],
                tile_b[b_off + 2u],
                tile_b[b_off + 3u],
            );
            c0 = fma(vec4<f32>(tile_a[(tr + 0u) * 16u + k]), bv, c0);
            c1 = fma(vec4<f32>(tile_a[(tr + 1u) * 16u + k]), bv, c1);
            c2 = fma(vec4<f32>(tile_a[(tr + 2u) * 16u + k]), bv, c2);
            c3 = fma(vec4<f32>(tile_a[(tr + 3u) * 16u + k]), bv, c3);
        }
        workgroupBarrier();
    }

    let out_r = block_row + lid.y * 4u;
    let out_c = block_col + lid.x * 4u;
    var rows = array<vec4<f32>, 4>(c0, c1, c2, c3);
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let r = out_r + i;
        if (r < dims.m && out_c < dims.n) {
            let v = rows[i];
            c_buf[r * dims.n + out_c + 0u] = v.x;
            c_buf[r * dims.n + out_c + 1u] = v.y;
            c_buf[r * dims.n + out_c + 2u] = v.z;
            c_buf[r * dims.n + out_c + 3u] = v.w;
        }
    }
}
"""


def reg_gemm_grid(m: int, n: int, bm: int = 64, bn: int = 64) -> tuple[int, int, int]:
    if m < 0 or n < 0:
        raise ValueError("matrix dimensions must be non-negative")
    if bm <= 0 or bn <= 0:
        raise ValueError("block tile dimensions must be positive")
    if m == 0 or n == 0:
        return (0, 0, 1)
    return ((n + bn - 1) // bn, (m + bm - 1) // bm, 1)


def register_gemm_wgsl(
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
    wg = reg_gemm_grid(m, n, bm=64, bn=64)
    (out,) = gpu_ctx.run_kernel(
        _MISSING_WRITE_GUARD_WGSL,
        inputs=[arr_a, arr_b],
        output_specs=[((m, n), np.float32)],
        workgroups=wg,
        uniforms=pack_u32(m, k_a, n),
    )
    return out
