# BUG: rnn_step_backward computes dh_prev as da @ U instead of da @ U.T.
# ruff: noqa: F821
import numpy as np


def rnn_step_backward(dh_next, cache):
    x, h_prev, W, U, emb_cache, act_cache = cache
    da = tanh_backward(dh_next, act_cache)
    db = np.sum(da, axis=0)
    dW = x.T @ da
    dU = h_prev.T @ da
    dx = da @ W.T
    dE = embedding_backward(dx, emb_cache)
    dh_prev = da @ U
    return dh_prev, dE, dW, dU, db
