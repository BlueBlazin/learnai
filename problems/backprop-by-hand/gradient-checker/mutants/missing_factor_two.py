# BUG: numeric_grad divides by h instead of 2 * h.
import numpy as np


def numeric_grad(f, x, h=1e-5):
    if h <= 0:
        raise ValueError(f"h must be positive, got {h}")
    x_arr = np.array(x, dtype=np.float64, copy=True)
    grad = np.zeros_like(x_arr, dtype=np.float64)
    for idx in np.ndindex(x_arr.shape):
        orig = x_arr[idx]
        x_arr[idx] = orig + h
        f_plus = float(f(x_arr.copy()))
        x_arr[idx] = orig - h
        f_minus = float(f(x_arr.copy()))
        x_arr[idx] = orig
        grad[idx] = (f_plus - f_minus) / h
    return grad
