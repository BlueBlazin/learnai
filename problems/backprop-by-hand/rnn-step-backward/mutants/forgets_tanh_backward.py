# BUG: rnn_step_backward skips tanh_backward and treats dh_next directly as the pre-activation gradient da.
# ruff: noqa: F821
import numpy as np


def rnn_step_backward(dh_next, cache):
    x, h_prev, W, U, emb_cache, act_cache = cache
    da = np.asarray(dh_next, dtype=np.float64)
    if da.shape != act_cache.shape:
        raise ValueError(f"expected dh_next shape {act_cache.shape}, got {da.shape}")
    db = np.sum(da, axis=0)
    dW = x.T @ da
    dU = h_prev.T @ da
    dx = da @ W.T
    dE = embedding_backward(dx, emb_cache)
    dh_prev = da @ U.T
    return dh_prev, dE, dW, dU, db
