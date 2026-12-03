from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_struct, pack_u32

_FUSED_RMSNORM_FWD_WGSL = """
struct Params {
    rows: u32,
    cols: u32,
    eps: f32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> res_in: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> h_out: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

var<workgroup> ssum: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    if (row >= params.rows) {
        return;
    }
    let tid = lid.x;
    let base = row * params.cols;

    var sum_sq: f32 = 0.0;
    for (var col: u32 = tid; col < params.cols; col = col + 256u) {
        let h_val = x_in[base + col] + res_in[base + col];
        h_out[base + col] = h_val;
        sum_sq = sum_sq + h_val * h_val;
    }

    ssum[tid] = sum_sq;
    workgroupBarrier();

    var s: u32 = 128u;
    loop {
        if (s == 0u) {
            break;
        }
        if (tid < s) {
            ssum[tid] = ssum[tid] + ssum[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }

    let rstd = inverseSqrt(ssum[0] / f32(params.cols) + params.eps);
    for (var col: u32 = tid; col < params.cols; col = col + 256u) {
        y_out[base + col] = h_out[base + col] * rstd * weight[col];
    }
}
"""

_FUSED_RMSNORM_BWD_ROW_WGSL = """
struct Params {
    rows: u32,
    cols: u32,
    eps: f32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read> dy_in: array<f32>;
@group(0) @binding(1) var<storage, read> h_in: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> dx_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> dw_partial: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

var<workgroup> sh2: array<f32, 256>;
var<workgroup> sdot: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    if (row >= params.rows) {
        return;
    }
    let tid = lid.x;
    let base = row * params.cols;

    var sum_h2: f32 = 0.0;
    var sum_dot: f32 = 0.0;
    for (var col: u32 = tid; col < params.cols; col = col + 256u) {
        let h_val = h_in[base + col];
        let dy_val = dy_in[base + col];
        let w_val = weight[col];
        sum_h2 = sum_h2 + h_val * h_val;
        sum_dot = sum_dot + dy_val * w_val * h_val;
    }

    sh2[tid] = sum_h2;
    sdot[tid] = sum_dot;
    workgroupBarrier();

    var s: u32 = 128u;
    loop {
        if (s == 0u) {
            break;
        }
        if (tid < s) {
            sh2[tid] = sh2[tid] + sh2[tid + s];
            sdot[tid] = sdot[tid] + sdot[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }

    let inv_d = 1.0 / f32(params.cols);
    let rstd = inverseSqrt(sh2[0] * inv_d + params.eps);
    let coeff = (rstd * rstd * inv_d) * sdot[0];

    for (var col: u32 = tid; col < params.cols; col = col + 256u) {
        let h_val = h_in[base + col];
        let dy_val = dy_in[base + col];
        let w_val = weight[col];
        dx_out[base + col] = rstd * (dy_val * w_val - coeff * h_val);
        dw_partial[base + col] = dy_val * h_val * rstd;
    }
}
"""

_REDUCE_DW_COL_WGSL = """
struct Dims {
    rows: u32,
    cols: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> dw_partial: array<f32>;
@group(0) @binding(1) var<storage, read_write> dweight: array<f32>;
@group(0) @binding(2) var<uniform> dims: Dims;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    if (col >= dims.cols) {
        return;
    }
    var acc: f32 = 0.0;
    for (var r: u32 = 0u; r < dims.rows; r = r + 1u) {
        acc = acc + dw_partial[r * dims.cols + col];
    }
    dweight[col] = acc;
}
"""


def rmsnorm_residual_bytes(n_rows: int, d_model: int) -> tuple[int, int]:
    """Return ``(unfused_bytes, fused_bytes)`` of float32 global memory traffic."""
    m = int(n_rows)
    d = int(d_model)
    if m < 0 or d < 0:
        raise ValueError(f"n_rows and d_model must be non-negative, got ({m}, {d})")
    if m == 0 or d == 0:
        return (0, 0)
    unfused = (5 * m * d + d) * 4
    fused = (4 * m * d + d) * 4
    return (unfused, fused)


def fused_rmsnorm_residual_fwd(
    x: np.ndarray,
    residual: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-5,
    *,
    ctx: WGPUContext | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute fused ``h = x + residual`` and ``y = rmsnorm(h, weight, eps)`` in 1 GPU dispatch."""
    x_arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    r_arr = np.ascontiguousarray(np.asarray(residual, dtype=np.float32))
    w_arr = np.ascontiguousarray(np.asarray(weight, dtype=np.float32))
    eps_f = float(eps)
    if x_arr.ndim != 2:
        raise ValueError(f"x must be 2-D, got shape {x_arr.shape}")
    if r_arr.shape != x_arr.shape:
        raise ValueError(f"residual shape {r_arr.shape} must match x shape {x_arr.shape}")
    if w_arr.ndim != 1 or w_arr.shape[0] != x_arr.shape[1]:
        raise ValueError(f"weight must have shape ({x_arr.shape[1]},), got {w_arr.shape}")
    if eps_f <= 0.0:
        raise ValueError(f"eps must be positive, got {eps_f}")

    rows, cols = x_arr.shape
    if rows == 0 or cols == 0:
        return (
            np.empty((rows, cols), dtype=np.float32),
            np.empty((rows, cols), dtype=np.float32),
        )

    gpu_ctx = ctx if ctx is not None else get_context()
    y_out, h_out = gpu_ctx.run_kernel(
        _FUSED_RMSNORM_FWD_WGSL,
        inputs=[x_arr, r_arr, w_arr],
        output_specs=[((rows, cols), np.float32), ((rows, cols), np.float32)],
        workgroups=(rows, 1, 1),
        uniforms=pack_struct("IIfI", rows, cols, eps_f, 0),
    )
    return y_out, h_out


def fused_rmsnorm_residual_bwd(
    dy: np.ndarray,
    h: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-5,
    *,
    ctx: WGPUContext | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(dx, dweight)`` for fused RMSNorm + residual add on GPU."""
    dy_arr = np.ascontiguousarray(np.asarray(dy, dtype=np.float32))
    h_arr = np.ascontiguousarray(np.asarray(h, dtype=np.float32))
    w_arr = np.ascontiguousarray(np.asarray(weight, dtype=np.float32))
    eps_f = float(eps)
    if dy_arr.ndim != 2:
        raise ValueError(f"dy must be 2-D, got shape {dy_arr.shape}")
    if h_arr.shape != dy_arr.shape:
        raise ValueError(f"h shape {h_arr.shape} must match dy shape {dy_arr.shape}")
    if w_arr.ndim != 1 or w_arr.shape[0] != dy_arr.shape[1]:
        raise ValueError(f"weight must have shape ({dy_arr.shape[1]},), got {w_arr.shape}")
    if eps_f <= 0.0:
        raise ValueError(f"eps must be positive, got {eps_f}")

    rows, cols = dy_arr.shape
    if rows == 0:
        return (
            np.empty((0, cols), dtype=np.float32),
            np.zeros((cols,), dtype=np.float32),
        )
    if cols == 0:
        return (
            np.empty((rows, 0), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    gpu_ctx = ctx if ctx is not None else get_context()
    dy_buf = gpu_ctx.upload(dy_arr)
    h_buf = gpu_ctx.upload(h_arr)
    w_buf = gpu_ctx.upload(w_arr)
    dx_buf = gpu_ctx.alloc((rows, cols), dtype=np.float32)
    dw_partial_buf = gpu_ctx.alloc((rows, cols), dtype=np.float32)
    dw_buf = gpu_ctx.alloc((cols,), dtype=np.float32)
    try:
        gpu_ctx.dispatch(
            _FUSED_RMSNORM_BWD_ROW_WGSL,
            [dy_buf, h_buf, w_buf, dx_buf, dw_partial_buf, pack_struct("IIfI", rows, cols, eps_f, 0)],
            workgroups=(rows, 1, 1),
        )
        gpu_ctx.dispatch(
            _REDUCE_DW_COL_WGSL,
            [dw_partial_buf, dw_buf, pack_u32(rows, cols)],
            workgroups=((cols + 255) // 256, 1, 1),
        )
        dx = dx_buf.read()
        dweight = dw_buf.read()
    finally:
        for buf in (dy_buf, h_buf, w_buf, dx_buf, dw_partial_buf, dw_buf):
            buf.free()
    return dx, dweight
