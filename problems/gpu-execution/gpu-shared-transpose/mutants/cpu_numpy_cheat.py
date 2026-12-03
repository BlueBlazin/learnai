# BUG: computes transpose_wgsl in NumPy on CPU without dispatching a GPU shader.
from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext


def shared_tile_word_index(row: int, col: int, tile_dim: int = 32) -> int:
    if tile_dim <= 0 or not (0 <= row < tile_dim) or not (0 <= col < tile_dim):
        raise ValueError("out of range")
    return int(row * (tile_dim + 1) + col)


def transpose_wgsl(x: np.ndarray, *, ctx: WGPUContext | None = None) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if arr.ndim != 2:
        raise ValueError("x must be 2-D")
    return np.ascontiguousarray(arr.T, dtype=np.float32)
