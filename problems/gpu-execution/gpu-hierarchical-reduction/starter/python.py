from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUBuffer, WGPUContext, get_context, pack_u32


def two_pass_workgroups(
    n: int,
    block_size: int = 256,
    elems_per_thread: int = 2,
) -> tuple[int, int]:
    """Compute (pass1_workgroups, pass2_workgroups) for a two-pass GPU reduction.

    Args:
        n: Number of input elements (>= 0).
        block_size: Threads per workgroup (>= 1).
        elems_per_thread: Elements accumulated per thread in pass 1 (>= 1).

    Returns:
        ``(pass1, pass2)`` where ``pass1`` is ``ceil(n / (block_size * elems_per_thread))``
        and ``pass2`` is ``1`` when ``pass1 > 1`` else ``0`` (with ``(0, 0)`` for ``n == 0``).
    """
    raise NotImplementedError


def two_pass_reduce_sum(
    x: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> float:
    """Sum an arbitrary 1-D float32 array on GPU in at most 2 dispatches and 1 scalar readback.

    Args:
        x: 1-D float32 array of shape ``(N,)``.
        ctx: Optional ``WGPUContext``; defaults to ``get_context()``.

    Returns:
        Python ``float`` equal to the sum of all elements in ``x`` (``0.0`` if empty).
    """
    raise NotImplementedError


def privatized_atomic_sum_i32(
    x: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
    counter: WGPUBuffer | None = None,
) -> int:
    """Sum a 1-D int32 array on GPU in 1 dispatch using workgroup privatization and atomicAdd.

    Args:
        x: 1-D int32 array of shape ``(N,)``.
        ctx: Optional ``WGPUContext``; defaults to ``get_context()``.
        counter: Optional 1-element ``uint32`` ``WGPUBuffer`` incremented via
            ``atomicAdd(&atomic_count[0], 1u)`` on every global ``atomicAdd`` to the sum.

    Returns:
        Python ``int`` equal to the exact sum of all elements in ``x`` (``0`` if empty).
    """
    raise NotImplementedError
