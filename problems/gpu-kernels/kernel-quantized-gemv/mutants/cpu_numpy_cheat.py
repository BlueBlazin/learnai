# BUG: Unpacks weights and computes the matrix-vector product on CPU in NumPy without dispatching any WGSL shader.
from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext


def pack_int4_weights(w_q: np.ndarray) -> np.ndarray:
    arr = np.asarray(w_q)
    if arr.ndim != 2 or not np.issubdtype(arr.dtype, np.integer) or arr.shape[1] % 8 != 0:
        raise ValueError("invalid w_q")
    n, k = arr.shape
    if n == 0 or k == 0:
        return np.empty((n, k // 8), dtype=np.uint32)
    if int(arr.min()) < 0 or int(arr.max()) > 15:
        raise ValueError("codes out of range")
    reshaped = arr.astype(np.uint32).reshape(n, k // 8, 8)
    packed = np.zeros((n, k // 8), dtype=np.uint32)
    for i in range(8):
        packed |= reshaped[:, :, i] << np.uint32(4 * i)
    return np.ascontiguousarray(packed, dtype=np.uint32)


def quantized_gemv_wgsl(
    x: np.ndarray,
    w_packed: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
    group_size: int = 64,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    x_arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    wp_arr = np.ascontiguousarray(np.asarray(w_packed))
    sc_arr = np.ascontiguousarray(np.asarray(scales, dtype=np.float32))
    bi_arr = np.ascontiguousarray(np.asarray(biases, dtype=np.float32))
    gs = int(group_size)
    if x_arr.ndim != 1 or wp_arr.ndim != 2 or wp_arr.dtype != np.uint32 or gs <= 0 or gs % 8 != 0:
        raise ValueError("invalid inputs")
    n, num_words = wp_arr.shape
    k = x_arr.shape[0]
    if num_words * 8 != k or k % gs != 0 or sc_arr.shape != (n, k // gs) or bi_arr.shape != (n, k // gs):
        raise ValueError("shape mismatch")
    if n == 0:
        return np.empty((0,), dtype=np.float32)
    if k == 0:
        return np.zeros((n,), dtype=np.float32)
    codes = np.empty((n, num_words, 8), dtype=np.float32)
    for i in range(8):
        codes[:, :, i] = ((wp_arr >> np.uint32(4 * i)) & np.uint32(0xF)).astype(np.float32)
    w_deq = codes.reshape(n, k) * np.repeat(sc_arr, gs, axis=1) + np.repeat(bi_arr, gs, axis=1)
    return np.ascontiguousarray(w_deq @ x_arr, dtype=np.float32)
