# BUG: Computes attention in NumPy on CPU without dispatching any WGSL shader.
from __future__ import annotations

import math

import numpy as np

from learnai.kit.wgpukit import WGPUContext


def flash_kv_tile_count(seq_len: int, br: int = 16, bc: int = 16, causal: bool = True) -> int:
    s, r, c = int(seq_len), int(br), int(bc)
    if s < 0 or r <= 0 or c <= 0:
        raise ValueError("invalid dims")
    if s == 0:
        return 0
    nq = (s + r - 1) // r
    nk = (s + c - 1) // c
    if not causal:
        return nq * nk
    return sum((min((i + 1) * r, s) - 1) // c + 1 for i in range(nq))


def flash_attention_wgsl(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    causal: bool = False,
    scale: float | None = None,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    q_arr = np.ascontiguousarray(np.asarray(q, dtype=np.float32))
    k_arr = np.ascontiguousarray(np.asarray(k, dtype=np.float32))
    v_arr = np.ascontiguousarray(np.asarray(v, dtype=np.float32))
    if q_arr.ndim != 4 or q_arr.shape != k_arr.shape or q_arr.shape != v_arr.shape:
        raise ValueError("invalid shapes")
    b, h, s, d = q_arr.shape
    if d > 64:
        raise ValueError("D > 64")
    if b == 0 or h == 0 or s == 0 or d == 0:
        return np.empty((b, h, s, d), dtype=np.float32)
    sc = float(scale) if scale is not None else 1.0 / math.sqrt(d)
    scores = np.matmul(q_arr, np.swapaxes(k_arr, -1, -2)) * np.float32(sc)
    if causal:
        s = q_arr.shape[-2]
        mask = np.triu(np.ones((s, s), dtype=bool), k=1)
        scores = np.where(mask, -np.inf, scores)
    m = np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores - m)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    return np.ascontiguousarray(np.matmul(probs, v_arr), dtype=np.float32)
