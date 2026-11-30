# BUG: numeric_grad perturbs the caller's array in place and leaves it modified.
import numpy as np


def numeric_grad(f, x, h=1e-5):
    if h <= 0:
        raise ValueError(f"h must be positive, got {h}")
    x_arr = np.asarray(x, dtype=np.float64)
    grad = np.zeros_like(x_arr, dtype=np.float64)
    for idx in np.ndindex(x_arr.shape):
        x_arr[idx] = x_arr[idx] + h
        f_plus = float(f(x_arr.copy()))
        x_arr[idx] = x_arr[idx] - 2.0 * h
        f_minus = float(f(x_arr.copy()))
        grad[idx] = (f_plus - f_minus) / (2.0 * h)
    return grad
