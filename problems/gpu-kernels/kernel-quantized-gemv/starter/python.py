from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32


def pack_int4_weights(w_q: np.ndarray) -> np.ndarray:
    """Pack ``(N, K)`` uint8 4-bit codes (``K % 8 == 0``) into ``(N, K // 8)`` uint32 words."""
    raise NotImplementedError


def quantized_gemv_wgsl(
    x: np.ndarray,
    w_packed: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
    group_size: int = 64,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    """Compute ``y = x @ dequant(w_packed)^T`` in 1 WGSL dispatch with in-register unpacking."""
    raise NotImplementedError
