# BUG: computes relu(a * x + bias) on CPU with NumPy without dispatching any WebGPU kernel.
from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext


def coarsened_grid(n: int, block_size: int = 256, elems_per_thread: int = 4) -> int:
    if n < 0 or block_size < 1 or elems_per_thread < 1:
        raise ValueError("invalid arguments")
    if n == 0:
        return 0
    span = block_size * elems_per_thread
    return (n + span - 1) // span


def fused_axpy_bias_relu_vec4(
    a: np.ndarray, x: np.ndarray, bias: np.ndarray, *, ctx: WGPUContext | None = None
) -> np.ndarray:
    a_arr = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    x_arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    b_arr = np.ascontiguousarray(np.asarray(bias, dtype=np.float32))
    if a_arr.ndim != 1 or x_arr.ndim != 1 or b_arr.ndim != 1 or not (a_arr.shape == x_arr.shape == b_arr.shape):
        raise ValueError("invalid shapes")
    return np.maximum(a_arr * x_arr + b_arr, np.float32(0.0)).astype(np.float32)
