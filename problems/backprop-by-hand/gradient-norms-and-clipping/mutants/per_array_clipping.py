# BUG: clip_grad_norm clips each array by its own L2 norm instead of the global L2 norm across all arrays.
# ruff: noqa: F821
import numpy as np


def clip_grad_norm(grads, max_norm, eps=1e-6):
    max_norm = float(max_norm)
    if max_norm < 0.0:
        raise ValueError(f"max_norm must be non-negative, got {max_norm}")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")
    total_norm = global_grad_norm(grads)
    clipped = {}
    for k, g in grads.items():
        arr = np.asarray(g, dtype=np.float64)
        arr_norm = float(np.linalg.norm(arr))
        coef = min(max_norm / (arr_norm + eps), 1.0)
        clipped[k] = arr * coef
    return clipped, total_norm
