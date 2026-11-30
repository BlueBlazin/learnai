# BUG: rnn_step_backward averages db over the batch instead of summing over axis 0.
# ruff: noqa: F821
import numpy as np


def rnn_step_backward(dh_next, cache):
    x, h_prev, W, U, emb_cache, act_cache = cache
    da = tanh_backward(dh_next, act_cache)
    db = np.mean(da, axis=0)
    dW = x.T @ da
    dU = h_prev.T @ da
    dx = da @ W.T
    dE = embedding_backward(dx, emb_cache)
    dh_prev = da @ U.T
    return dh_prev, dE, dW, dU, db
