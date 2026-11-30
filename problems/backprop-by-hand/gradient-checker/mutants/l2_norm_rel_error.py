# BUG: rel_error uses the L2 norm instead of the max (L-infinity) norm.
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
    diff = float(np.linalg.norm(a - n))
    scale = max(float(np.linalg.norm(a)), float(np.linalg.norm(n)), float(eps))
    return diff / scale
