from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32


def shared_tile_word_index(row: int, col: int, tile_dim: int = 32) -> int:
    """Return the linear 4-byte word index in a ``+1``-padded shared-memory tile.

    Args:
        row: Logical tile row in ``[0, tile_dim)``.
        col: Logical tile column in ``[0, tile_dim)``.
        tile_dim: Square tile width (> 0).

    Returns:
        Linear word index ``row * (tile_dim + 1) + col`` giving 1-way (zero) bank conflicts
        for both row and column warp accesses.
    """
    raise NotImplementedError


def transpose_wgsl(
    x: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    """Transpose a 2-D float32 matrix on GPU using a ``16x16`` ``+1``-padded WGSL tile.

    Args:
        x: 2-D float32 matrix of shape ``(M, N)``.
        ctx: Optional ``WGPUContext``; defaults to ``get_context()``.

    Returns:
        C-contiguous float32 ``np.ndarray`` of shape ``(N, M)`` equal to ``x.T``.
    """
    raise NotImplementedError
