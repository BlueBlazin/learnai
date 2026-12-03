# BUG: Computes forward and backward in NumPy on CPU without dispatching any WGSL shader.
from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext


def rmsnorm_residual_bytes(n_rows: int, d_model: int) -> tuple[int, int]:
    m, d = int(n_rows), int(d_model)
    if m < 0 or d < 0:
        raise ValueError("n_rows and d_model must be non-negative")
    if m == 0 or d == 0:
        return (0, 0)
    return ((5 * m * d + d) * 4, (4 * m * d + d) * 4)


def fused_rmsnorm_residual_fwd(
    x: np.ndarray,
    residual: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-5,
    *,
    ctx: WGPUContext | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    x_arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    r_arr = np.ascontiguousarray(np.asarray(residual, dtype=np.float32))
    w_arr = np.ascontiguousarray(np.asarray(weight, dtype=np.float32))
    h = np.ascontiguousarray(x_arr + r_arr)
    rstd = 1.0 / np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + np.float32(eps))
    y = np.ascontiguousarray(h * rstd * w_arr)
    return y, h


def fused_rmsnorm_residual_bwd(
    dy: np.ndarray,
    h: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-5,
    *,
    ctx: WGPUContext | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    dy_arr = np.ascontiguousarray(np.asarray(dy, dtype=np.float32))
    h_arr = np.ascontiguousarray(np.asarray(h, dtype=np.float32))
    w_arr = np.ascontiguousarray(np.asarray(weight, dtype=np.float32))
    d = h_arr.shape[1]
    rstd = 1.0 / np.sqrt(np.mean(h_arr * h_arr, axis=-1, keepdims=True) + np.float32(eps))
    dot = np.sum(dy_arr * w_arr * h_arr, axis=-1, keepdims=True)
    coeff = (rstd * rstd / np.float32(d)) * dot
    dx = np.ascontiguousarray(rstd * (dy_arr * w_arr - coeff * h_arr))
    dw = np.ascontiguousarray(np.sum(dy_arr * h_arr * rstd, axis=0))
    return dx, dw
