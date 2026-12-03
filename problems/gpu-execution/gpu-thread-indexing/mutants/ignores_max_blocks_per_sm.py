# BUG: compute_occupancy omits spec.max_blocks_per_sm from the active_blocks minimum, overcounting occupancy for small 1-warp blocks.
from __future__ import annotations

import math
from collections.abc import Sequence

from learnai.kit.gpumodel import GPUSpec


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
    if threads_per_block <= 0 or threads_per_block > spec.max_threads_per_block:
        raise ValueError("threads_per_block out of range")
    if regs_per_thread < 0 or regs_per_thread > spec.max_regs_per_thread:
        raise ValueError("regs_per_thread out of range")
    if smem_bytes < 0:
        raise ValueError("smem_bytes must be non-negative")
    warps_per_block = math.ceil(threads_per_block / spec.warp_size)
    blocks_by_warps = spec.max_warps_per_sm // warps_per_block
    blocks_by_regs = (
        spec.regs_per_sm // (warps_per_block * spec.warp_size * regs_per_thread)
        if regs_per_thread > 0
        else spec.max_blocks_per_sm
    )
    blocks_by_smem = (
        spec.smem_per_sm_bytes // smem_bytes if smem_bytes > 0 else spec.max_blocks_per_sm
    )
    # Missing spec.max_blocks_per_sm cap when smem_bytes == 0 and regs are small.
    active_blocks = min(
        blocks_by_warps,
        blocks_by_regs if regs_per_thread > 0 else blocks_by_warps,
        blocks_by_smem if smem_bytes > 0 else blocks_by_warps,
    )
    active_warps = active_blocks * warps_per_block
    occupancy = active_warps / spec.max_warps_per_sm
    if active_blocks == blocks_by_warps:
        limiter = "warps"
    elif regs_per_thread > 0 and active_blocks == blocks_by_regs:
        limiter = "registers"
    elif smem_bytes > 0 and active_blocks == blocks_by_smem:
        limiter = "shared_memory"
    else:
        limiter = "blocks"
    return {
        "warps_per_block": warps_per_block,
        "blocks_by_warps": blocks_by_warps,
        "blocks_by_regs": blocks_by_regs,
        "blocks_by_smem": blocks_by_smem,
        "active_blocks": active_blocks,
        "active_warps": active_warps,
        "occupancy": occupancy,
        "limiter": limiter,
    }


def roofline_attainable(
    flops: float, bytes_moved: float, peak_flops: float, peak_bw: float
) -> dict[str, float | str]:
    if flops < 0 or bytes_moved <= 0 or peak_flops <= 0 or peak_bw <= 0:
        raise ValueError("invalid roofline input")
    ai = float(flops) / float(bytes_moved)
    ridge = float(peak_flops) / float(peak_bw)
    attainable = min(float(peak_flops), ai * float(peak_bw))
    bound = "memory" if ai < ridge else "compute"
    return {
        "arithmetic_intensity": ai,
        "ridge_point": ridge,
        "attainable_flops_per_s": attainable,
        "bound": bound,
    }
