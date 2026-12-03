from __future__ import annotations

import math

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32


def online_softmax_merge(
    m_a: float,
    d_a: float,
    m_b: float,
    d_b: float,
) -> tuple[float, float]:
    """Merge two online softmax summaries ``(m_a, d_a)`` and ``(m_b, d_b)``."""
    raise NotImplementedError


def fused_softmax_wgsl(
    x: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    """Compute row-wise softmax on GPU in one WGSL dispatch with zero scratch buffers."""
    raise NotImplementedError
