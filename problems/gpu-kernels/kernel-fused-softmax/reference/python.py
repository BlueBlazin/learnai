from __future__ import annotations

import math

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_FUSED_SOFTMAX_WGSL = """
struct Dims {
    rows: u32,
    cols: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> dims: Dims;

var<workgroup> smax: array<f32, 256>;
var<workgroup> ssum: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    if (row >= dims.rows) {
        return;
    }
    let tid = lid.x;
    let base = row * dims.cols;

    var m_local: f32 = -3.402823466e+38;
    var d_local: f32 = 0.0;
    for (var col: u32 = tid; col < dims.cols; col = col + 256u) {
        let v = src[base + col];
        let m_new = max(m_local, v);
        if (d_local > 0.0) {
            d_local = d_local * exp(m_local - m_new) + exp(v - m_new);
        } else {
            d_local = exp(v - m_new);
        }
        m_local = m_new;
    }

    smax[tid] = m_local;
    ssum[tid] = d_local;
    workgroupBarrier();

    var s: u32 = 128u;
    loop {
        if (s == 0u) {
            break;
        }
        if (tid < s) {
            let m_a = smax[tid];
            let d_a = ssum[tid];
            let m_b = smax[tid + s];
            let d_b = ssum[tid + s];
            let m_new = max(m_a, m_b);
            var d_new: f32 = 0.0;
            if (d_a > 0.0) {
                d_new = d_new + d_a * exp(m_a - m_new);
            }
            if (d_b > 0.0) {
                d_new = d_new + d_b * exp(m_b - m_new);
            }
            smax[tid] = m_new;
            ssum[tid] = d_new;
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


def online_softmax_merge(
    m_a: float,
    d_a: float,
    m_b: float,
    d_b: float,
) -> tuple[float, float]:
    """Merge two online softmax summaries ``(m_a, d_a)`` and ``(m_b, d_b)``."""
    da = float(d_a)
    db = float(d_b)
    if da < 0.0 or db < 0.0:
        raise ValueError(f"denominators must be non-negative, got d_a={da}, d_b={db}")
    if da == 0.0 and db == 0.0:
        return (float("-inf"), 0.0)
    if da == 0.0:
        return (float(m_b), db)
    if db == 0.0:
        return (float(m_a), da)
    ma = float(m_a)
    mb = float(m_b)
    m = max(ma, mb)
    d = da * math.exp(ma - m) + db * math.exp(mb - m)
    return (m, d)


def fused_softmax_wgsl(
    x: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    """Compute row-wise softmax on GPU in one WGSL dispatch with zero scratch buffers."""
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if arr.ndim != 2:
        raise ValueError(f"x must be 2-D, got shape {arr.shape}")
    rows, cols = arr.shape
    if rows == 0 or cols == 0:
        return np.empty((rows, cols), dtype=np.float32)

    gpu_ctx = ctx if ctx is not None else get_context()
    (out,) = gpu_ctx.run_kernel(
        _FUSED_SOFTMAX_WGSL,
        inputs=[arr],
        output_specs=[((rows, cols), np.float32)],
        workgroups=(rows, 1, 1),
        uniforms=pack_u32(rows, cols),
    )
    return out
