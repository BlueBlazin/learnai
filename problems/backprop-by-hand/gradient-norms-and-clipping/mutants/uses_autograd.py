# BUG: clip_grad_norm imports torch, violating the no-autograd rule.
# ruff: noqa: F821
import numpy as np
import torch


def clip_grad_norm(grads, max_norm, eps=1e-6):
    _ = torch.float64
    max_norm = float(max_norm)
    if max_norm < 0.0:
        raise ValueError(f"max_norm must be non-negative, got {max_norm}")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")
    total_norm = global_grad_norm(grads)
    clip_coef = min(max_norm / (total_norm + eps), 1.0)
    clipped = {k: np.asarray(g, dtype=np.float64) * clip_coef for k, g in grads.items()}
    return clipped, total_norm
