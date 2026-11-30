# BUG: tanh_backward computes dout * (1 - x^2) from the input x instead of 1 - tanh(x)^2.
import numpy as np


def tanh_forward(x):
    x_arr = np.asarray(x, dtype=np.float64)
    out = np.tanh(x_arr)
    return out, x_arr


def tanh_backward(dout, cache):
    x_arr = cache
    dout_arr = np.asarray(dout, dtype=np.float64)
    if dout_arr.shape != x_arr.shape:
        raise ValueError(f"expected dout shape {x_arr.shape}, got {dout_arr.shape}")
    return dout_arr * (1.0 - x_arr * x_arr)
