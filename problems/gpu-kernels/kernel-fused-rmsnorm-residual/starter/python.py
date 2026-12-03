from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_struct, pack_u32


def rmsnorm_residual_bytes(n_rows: int, d_model: int) -> tuple[int, int]:
    """Return ``(unfused_bytes, fused_bytes)`` of float32 global memory traffic."""
    raise NotImplementedError


def fused_rmsnorm_residual_fwd(
    x: np.ndarray,
    residual: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-5,
    *,
    ctx: WGPUContext | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute fused ``h = x + residual`` and ``y = rmsnorm(h, weight, eps)`` in 1 GPU dispatch."""
    raise NotImplementedError


def fused_rmsnorm_residual_bwd(
    dy: np.ndarray,
    h: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-5,
    *,
    ctx: WGPUContext | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(dx, dweight)`` for fused RMSNorm + residual add on GPU."""
    raise NotImplementedError
