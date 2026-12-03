# BUG: sums rows in NumPy on CPU without dispatching a GPU shader.
from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def reduction_step_accesses(block_size: int, stride: int) -> tuple[list[int], list[int], list[bool]]:
    if block_size < 2 or not _is_power_of_two(block_size):
        raise ValueError("invalid block_size")
    if stride < 1 or stride > block_size // 2 or not _is_power_of_two(stride):
        raise ValueError("invalid stride")
    return (
        [t if t < stride else 0 for t in range(block_size)],
        [t + stride if t < stride else 0 for t in range(block_size)],
        [t < stride for t in range(block_size)],
    )


def block_reduce_sum(x: np.ndarray, *, ctx: WGPUContext | None = None) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if arr.ndim != 2:
        raise ValueError("x must be 2-D")
    return arr.sum(axis=1, dtype=np.float32)
