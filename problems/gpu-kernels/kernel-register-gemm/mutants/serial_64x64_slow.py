# BUG: Uses a 64x64 workgroup grid and vec4<f32> but loops sequentially over 16 separate 16x16 sub-tiles instead of 4x4 register blocking across K, running >6x slower on 1024^3.
from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_SERIAL_64X64_WGSL = """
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
    let lidx = lid.y * 17u + lid.x;
    let num_tiles = (dims.k + 15u) / 16u;
    var dummy_v = vec4<f32>(0.0);

    for (var sr: u32 = 0u; sr < 4u; sr = sr + 1u) {
        for (var sc: u32 = 0u; sc < 4u; sc = sc + 1u) {
            let row = wid.y * 64u + sr * 16u + lid.y;
            let col = wid.x * 64u + sc * 16u + lid.x;
            var acc: f32 = 0.0;
            for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
                let a_col = t * 16u + lid.x;
                let b_row = t * 16u + lid.y;
                var va: f32 = 0.0;
                if (row < dims.m && a_col < dims.k) { va = a_buf[row * dims.k + a_col]; }
                var vb: f32 = 0.0;
                if (b_row < dims.k && col < dims.n) { vb = b_buf[b_row * dims.n + col]; }
                tile_a[lidx] = va;
                tile_b[lidx] = vb;
                workgroupBarrier();
                for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                    acc = fma(tile_a[lid.y * 17u + i], tile_b[i * 17u + lid.x], acc);
                }
                workgroupBarrier();
            }
            dummy_v.x = acc;
            if (row < dims.m && col < dims.n) {
                c_buf[row * dims.n + col] = dummy_v.x;
            }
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
        _SERIAL_64X64_WGSL,
        inputs=[arr_a, arr_b],
        output_specs=[((m, n), np.float32)],
        workgroups=wg,
        uniforms=pack_u32(m, k_a, n),
    )
    return out
