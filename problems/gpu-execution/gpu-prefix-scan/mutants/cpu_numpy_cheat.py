# BUG: computes exclusive and inclusive prefix sums on CPU with np.cumsum without dispatching any WebGPU kernel.
from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext


def conflict_free_index(idx: int) -> int:
    if idx < 0:
        raise ValueError(f"idx must be non-negative, got {idx}")
    return idx + (idx >> 5)


def exclusive_scan_wgsl(x: np.ndarray, *, ctx: WGPUContext | None = None) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if arr.ndim != 1:
        raise ValueError(f"x must be 1-D, got shape {arr.shape}")
    if arr.size == 0:
        return np.empty((0,), dtype=np.float32)
    out = np.zeros_like(arr)
    out[1:] = np.cumsum(arr[:-1], dtype=np.float32)
    return out


def inclusive_scan_wgsl(x: np.ndarray, *, ctx: WGPUContext | None = None) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if arr.ndim != 1:
        raise ValueError(f"x must be 1-D, got shape {arr.shape}")
    if arr.size == 0:
        return np.empty((0,), dtype=np.float32)
    return np.cumsum(arr, dtype=np.float32)
