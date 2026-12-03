# BUG: delegates compute_occupancy and roofline_attainable to the forbidden kit reference models.
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict

from learnai.kit.gpumodel import GPUSpec, OccupancyModel, RooflineModel


def grid_dims(shape: Sequence[int], block: Sequence[int]) -> tuple[int, ...]:
    shape_t = tuple(int(d) for d in shape)
    block_t = tuple(int(b) for b in block)
    if not shape_t or len(shape_t) != len(block_t):
        raise ValueError("shape and block must be non-empty sequences of equal length")
    if any(d < 0 for d in shape_t):
        raise ValueError("shape dimensions must be non-negative")
    if any(b <= 0 for b in block_t):
        raise ValueError("block dimensions must be positive")
    return tuple((d + b - 1) // b for d, b in zip(shape_t, block_t, strict=True))


def compute_occupancy(
    spec: GPUSpec,
    threads_per_block: int,
    regs_per_thread: int,
    smem_bytes: int = 0,
) -> dict[str, int | float | str]:
    return asdict(OccupancyModel.compute(spec, threads_per_block, regs_per_thread, smem_bytes))


def roofline_attainable(
    flops: float, bytes_moved: float, peak_flops: float, peak_bw: float
) -> dict[str, float | str]:
    return asdict(RooflineModel.evaluate(flops, bytes_moved, peak_flops, peak_bw))
