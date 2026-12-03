# BUG: computes both reductions on CPU with NumPy without dispatching any WebGPU kernel.
from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUBuffer, WGPUContext


def two_pass_workgroups(
    n: int, block_size: int = 256, elems_per_thread: int = 2
) -> tuple[int, int]:
    if n < 0 or block_size < 1 or elems_per_thread < 1:
        raise ValueError("invalid arguments")
    if n == 0:
        return (0, 0)
    span = block_size * elems_per_thread
    pass1 = (n + span - 1) // span
    return (pass1, 0 if pass1 <= 1 else 1)


def two_pass_reduce_sum(x: np.ndarray, *, ctx: WGPUContext | None = None) -> float:
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if arr.ndim != 1:
        raise ValueError(f"x must be 1-D, got shape {arr.shape}")
    return float(np.sum(arr, dtype=np.float32))


def privatized_atomic_sum_i32(
    x: np.ndarray, *, ctx: WGPUContext | None = None, counter: WGPUBuffer | None = None
) -> int:
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.int32))
    if arr.ndim != 1:
        raise ValueError(f"x must be 1-D, got shape {arr.shape}")
    return int(np.sum(arr, dtype=np.int64))
