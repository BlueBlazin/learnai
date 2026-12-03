# BUG: Omits exponential rescaling of denominators in online_softmax_merge, returning d_a + d_b without multiplying by exp(m_i - m).
from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_BAD_MERGE_WGSL = """
struct Dims { rows: u32, cols: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> dims: Dims;

var<workgroup> smax: array<f32, 256>;
var<workgroup> ssum: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x;
    if (row >= dims.rows) { return; }
    let tid = lid.x;
    let base = row * dims.cols;
    var m_local: f32 = -3.402823466e+38;
    var d_local: f32 = 0.0;
    for (var col: u32 = tid; col < dims.cols; col = col + 256u) {
        let v = src[base + col];
        let m_new = max(m_local, v);
        d_local = d_local + exp(v - m_new);
        m_local = m_new;
    }
    smax[tid] = m_local;
    ssum[tid] = d_local;
    workgroupBarrier();
    var s: u32 = 128u;
    loop {
        if (s == 0u) { break; }
        if (tid < s) {
            smax[tid] = max(smax[tid], smax[tid + s]);
            ssum[tid] = ssum[tid] + ssum[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    let row_max = smax[0];
    let row_sum = ssum[0];
    for (var col: u32 = tid; col < dims.cols; col = col + 256u) {
        dst[base + col] = exp(src[base + col] - row_max) / row_sum;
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
    return (m, da + db)


def fused_softmax_wgsl(x: np.ndarray, *, ctx: WGPUContext | None = None) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if arr.ndim != 2:
        raise ValueError("x must be 2-D")
    rows, cols = arr.shape
    if rows == 0 or cols == 0:
        return np.empty((rows, cols), dtype=np.float32)

    gpu_ctx = ctx if ctx is not None else get_context()
    (out,) = gpu_ctx.run_kernel(
        _BAD_MERGE_WGSL,
        inputs=[arr],
        output_specs=[((rows, cols), np.float32)],
        workgroups=(rows, 1, 1),
        uniforms=pack_u32(rows, cols),
    )
    return out
