from __future__ import annotations

import math

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_struct


def flash_kv_tile_count(
    seq_len: int,
    br: int = 16,
    bc: int = 16,
    causal: bool = True,
) -> int:
    """Return total K/V tile visits across all query blocks for one head."""
    raise NotImplementedError


def flash_attention_wgsl(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    causal: bool = False,
    scale: float | None = None,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    """Compute tiled FlashAttention-2 forward on ``(B, H, S, D)`` in 1 WGSL dispatch."""
    raise NotImplementedError
