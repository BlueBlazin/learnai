from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32


def reduction_step_accesses(
    block_size: int,
    stride: int,
) -> tuple[list[int], list[int], list[bool]]:
    """Return shared-memory word indices and active mask for one sequential reduction step.

    Args:
        block_size: Power-of-two workgroup size (>= 2).
        stride: Power-of-two reduction stride in ``[1, block_size // 2]``.

    Returns:
        ``(left_words, right_words, active_mask)``, each a list of length ``block_size``.
        Active threads (``tid < stride``) read ``(tid, tid + stride)``; inactive threads
        have ``(0, 0, False)``.
    """
    raise NotImplementedError


def block_reduce_sum(
    x: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    """Sum each row of a 2-D float32 array on GPU via sequential workgroup tree reduction.

    Args:
        x: 2-D float32 array of shape ``(R, N)``.
        ctx: Optional ``WGPUContext``; defaults to ``get_context()``.

    Returns:
        1-D float32 ``np.ndarray`` of shape ``(R,)`` with row sums.
    """
    raise NotImplementedError
