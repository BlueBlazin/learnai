# BUG: affine_backward computes dW = dout.T @ x instead of x.T @ dout.
import numpy as np


def affine_backward(dout, cache):
    x_arr, W_arr = cache
    dout_arr = np.asarray(dout, dtype=np.float64)
    expected = (x_arr.shape[0], W_arr.shape[1])
    if dout_arr.shape != expected:
        raise ValueError(f"expected dout shape {expected}, got {dout_arr.shape}")
    dx = dout_arr @ W_arr.T
    dW = dout_arr.T @ x_arr
    db = np.sum(dout_arr, axis=0)
    return dx, dW, db
