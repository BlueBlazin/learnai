# BUG: numeric_grad uses the one-sided difference (f(x + h) - f(x)) / h instead of central differences.
import numpy as np


def numeric_grad(f, x, h=1e-5):
    if h <= 0:
        raise ValueError(f"h must be positive, got {h}")
    x_arr = np.array(x, dtype=np.float64, copy=True)
    grad = np.zeros_like(x_arr, dtype=np.float64)
    f_0 = float(f(x_arr.copy())) if x_arr.size > 0 else 0.0
    for idx in np.ndindex(x_arr.shape):
        orig = x_arr[idx]
        x_arr[idx] = orig + h
        f_plus = float(f(x_arr.copy()))
        x_arr[idx] = orig
        grad[idx] = (f_plus - f_0) / h
    return grad
