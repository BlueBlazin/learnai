# BUG: Computes GEMM directly from global memory without var<workgroup> shared memory or workgroupBarrier().
from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_TILE = 16

_NAIVE_GEMM_WGSL = """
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

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.y;
    let col = gid.x;
    if (row >= dims.m || col >= dims.n) {
        return;
    }
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < dims.k; k = k + 1u) {
        acc = fma(a_buf[row * dims.k + k], b_buf[k * dims.n + col], acc);
    }
    c_buf[row * dims.n + col] = acc;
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
        _NAIVE_GEMM_WGSL,
        inputs=[arr_a, arr_b],
        output_specs=[((m, n), np.float32)],
        workgroups=wg,
        uniforms=pack_u32(m, k_a, n),
    )
    return out
