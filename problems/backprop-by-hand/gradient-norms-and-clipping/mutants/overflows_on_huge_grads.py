# BUG: global_grad_norm squares entries directly without max-rescaling, overflowing to inf on values near 1e200.
import numpy as np


def global_grad_norm(grads):
    total_sq = 0.0
    for g in grads.values():
        arr = np.asarray(g, dtype=np.float64)
        total_sq += float(np.sum(arr * arr))
    return float(np.sqrt(total_sq))
