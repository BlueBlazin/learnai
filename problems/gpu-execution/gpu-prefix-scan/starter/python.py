from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32


def conflict_free_index(idx: int) -> int:
    """Map a logical shared-memory word index to a bank-conflict-free padded index.

    Args:
        idx: Non-negative logical 4-byte word index.

    Returns:
        Padded word index ``idx + (idx >> 5)`` for 32-bank shared memory.
    """
    raise NotImplementedError


def exclusive_scan_wgsl(
    x: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    """Compute the exclusive prefix sum of a 1-D float32 array on GPU via Blelloch scan.

    Args:
        x: 1-D float32 array of shape ``(N,)``.
        ctx: Optional ``WGPUContext``; defaults to ``get_context()``.

    Returns:
        1-D float32 ``np.ndarray`` of shape ``(N,)`` with ``out[0] = 0`` and
        ``out[i] = sum(x[:i])``.
    """
    raise NotImplementedError


def inclusive_scan_wgsl(
    x: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    """Compute the inclusive prefix sum of a 1-D float32 array on GPU via Blelloch scan.

    Args:
        x: 1-D float32 array of shape ``(N,)``.
        ctx: Optional ``WGPUContext``; defaults to ``get_context()``.

    Returns:
        1-D float32 ``np.ndarray`` of shape ``(N,)`` with ``out[i] = sum(x[:i + 1])``.
    """
    raise NotImplementedError
