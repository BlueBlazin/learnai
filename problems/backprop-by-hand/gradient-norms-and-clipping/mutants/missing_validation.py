# BUG: clip_grad_norm skips validation on negative max_norm and non-positive eps.
# ruff: noqa: F821
import numpy as np


def clip_grad_norm(grads, max_norm, eps=1e-6):
    max_norm = float(max_norm)
    total_norm = global_grad_norm(grads)
    clip_coef = min(max_norm / (total_norm + eps), 1.0)
    clipped = {k: np.asarray(g, dtype=np.float64) * clip_coef for k, g in grads.items()}
    return clipped, total_norm
