# BUG: clip_grad_norm scales caller arrays in place instead of returning a new dict of fresh arrays.
# ruff: noqa: F821
import numpy as np


def clip_grad_norm(grads, max_norm, eps=1e-6):
    max_norm = float(max_norm)
    if max_norm < 0.0:
        raise ValueError(f"max_norm must be non-negative, got {max_norm}")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")
    total_norm = global_grad_norm(grads)
    clip_coef = min(max_norm / (total_norm + eps), 1.0)
    for k, g in grads.items():
        if isinstance(g, np.ndarray) and g.dtype == np.float64:
            g *= clip_coef
        else:
            grads[k] = np.asarray(g, dtype=np.float64) * clip_coef
    return grads, total_norm
