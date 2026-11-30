# BUG: clip_grad_norm performs elementwise value clipping with np.clip instead of scaling by the global L2 norm.
# ruff: noqa: F821
import numpy as np


def clip_grad_norm(grads, max_norm, eps=1e-6):
    max_norm = float(max_norm)
    if max_norm < 0.0:
        raise ValueError(f"max_norm must be non-negative, got {max_norm}")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")
    total_norm = global_grad_norm(grads)
    clipped = {k: np.clip(np.asarray(g, dtype=np.float64), -max_norm, max_norm) for k, g in grads.items()}
    return clipped, total_norm
