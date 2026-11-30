# BUG: rel_error omits eps from the denominator, returning NaN on all-zero arrays.
import numpy as np


def rel_error(analytic, numeric, eps=1e-8):
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    a = np.asarray(analytic, dtype=np.float64)
    n = np.asarray(numeric, dtype=np.float64)
    if a.shape != n.shape:
        raise ValueError(f"shape mismatch: analytic {a.shape} vs numeric {n.shape}")
    if a.size == 0:
        return 0.0
    max_diff = float(np.max(np.abs(a - n)))
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(n))))
    return np.float64(max_diff) / np.float64(scale)
