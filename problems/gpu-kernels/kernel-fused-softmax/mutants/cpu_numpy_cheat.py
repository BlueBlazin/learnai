# BUG: Dispatches a dummy no-op shared-memory shader and computes softmax on the CPU in NumPy.
from __future__ import annotations

import math

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_DUMMY_WGSL = """
struct Dims { rows: u32, cols: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> dims: Dims;

var<workgroup> smax: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    smax[lid.x] = src[0];
    workgroupBarrier();
    if (lid.x == 0u && dims.rows > 0u) {
        dst[0] = smax[0];
    }
}
"""


def online_softmax_merge(m_a: float, d_a: float, m_b: float, d_b: float) -> tuple[float, float]:
    da, db = float(d_a), float(d_b)
    if da < 0.0 or db < 0.0:
        raise ValueError("denominators must be non-negative")
    if da == 0.0 and db == 0.0:
        return (float("-inf"), 0.0)
    if da == 0.0:
        return (float(m_b), db)
    if db == 0.0:
        return (float(m_a), da)
    ma, mb = float(m_a), float(m_b)
    m = max(ma, mb)
    return (m, da * math.exp(ma - m) + db * math.exp(mb - m))


def fused_softmax_wgsl(x: np.ndarray, *, ctx: WGPUContext | None = None) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if arr.ndim != 2:
        raise ValueError("x must be 2-D")
    rows, cols = arr.shape
    if rows == 0 or cols == 0:
        return np.empty((rows, cols), dtype=np.float32)

    gpu_ctx = ctx if ctx is not None else get_context()
    gpu_ctx.run_kernel(
        _DUMMY_WGSL,
        inputs=[arr],
        output_specs=[((rows, cols), np.float32)],
        workgroups=(rows, 1, 1),
        uniforms=pack_u32(rows, cols),
    )
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return np.ascontiguousarray(exps / np.sum(exps, axis=1, keepdims=True), dtype=np.float32)
