# BUG: affine_backward sums dout over axis 1 instead of axis 0 for db.
import numpy as np


def affine_backward(dout, cache):
    x_arr, W_arr = cache
    dout_arr = np.asarray(dout, dtype=np.float64)
    expected = (x_arr.shape[0], W_arr.shape[1])
    if dout_arr.shape != expected:
        raise ValueError(f"expected dout shape {expected}, got {dout_arr.shape}")
    dx = dout_arr @ W_arr.T
    dW = x_arr.T @ dout_arr
    db = np.sum(dout_arr, axis=1)
    return dx, dW, db
