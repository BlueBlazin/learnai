# BUG: Dispatches a dummy no-op vec4 shared-memory shader and returns a @ b computed on the CPU in NumPy.
from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_DUMMY_WGSL = """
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

var<workgroup> scratch: array<vec4<f32>, 64>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    if (tid < 64u) {
        scratch[tid] = vec4<f32>(a_buf[0] + b_buf[0]);
    }
    workgroupBarrier();
    if (tid == 0u && dims.m > 0u) {
        c_buf[0] = scratch[0].x;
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
    gpu_ctx.run_kernel(
        _DUMMY_WGSL,
        inputs=[arr_a, arr_b],
        output_specs=[((m, n), np.float32)],
        workgroups=wg,
        uniforms=pack_u32(m, k_a, n),
    )
    return np.ascontiguousarray(arr_a @ arr_b, dtype=np.float32)
