from __future__ import annotations

import math
from collections.abc import Sequence

from learnai.kit.gpumodel import GPUSpec


def grid_dims(
    shape: Sequence[int],
    block: Sequence[int],
) -> tuple[int, ...]:
    """Return ceiling-divided workgroup counts for each axis of ``shape``.

    Args:
        shape: Non-empty sequence of non-negative problem dimensions.
        block: Sequence of positive workgroup dimensions with the same length as ``shape``.

    Returns:
        Tuple of integer workgroup counts covering ``shape``.
    """
    raise NotImplementedError


def compute_occupancy(
    spec: GPUSpec,
    threads_per_block: int,
    regs_per_thread: int,
    smem_bytes: int = 0,
) -> dict[str, int | float | str]:
    """Compute SM active blocks, active warps, occupancy fraction, and limiting resource.

    Args:
        spec: Hardware profile (for example ``GPUSpec.A100`` or ``GPUSpec.H100``).
        threads_per_block: Threads launched per block, in ``[1, spec.max_threads_per_block]``.
        regs_per_thread: 32-bit registers per thread, in ``[0, spec.max_regs_per_thread]``.
        smem_bytes: Shared memory allocated per block in bytes (non-negative).

    Returns:
        Dict with keys ``warps_per_block``, ``blocks_by_warps``, ``blocks_by_regs``,
        ``blocks_by_smem``, ``active_blocks``, ``active_warps``, ``occupancy``, and ``limiter``.
    """
    raise NotImplementedError


def roofline_attainable(
    flops: float,
    bytes_moved: float,
    peak_flops: float,
    peak_bw: float,
) -> dict[str, float | str]:
    """Evaluate the Williams-Waterman-Patterson roofline bound.

    Args:
        flops: Total floating-point operations (>= 0).
        bytes_moved: Total global memory bytes transferred (> 0).
        peak_flops: Peak compute throughput in FLOP/s (> 0).
        peak_bw: Peak memory bandwidth in bytes/s (> 0).

    Returns:
        Dict with keys ``arithmetic_intensity``, ``ridge_point``,
        ``attainable_flops_per_s``, and ``bound`` (``"memory"`` or ``"compute"``).
    """
    raise NotImplementedError
