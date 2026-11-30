# BUG: embedding_backward uses plain fancy-index +=, which silently overwrites repeated token rows instead of accumulating them.
import numpy as np


def embedding_backward(dx, cache):
    tokens, E_shape = cache
    dx_arr = np.asarray(dx, dtype=np.float64)
    expected = (*tokens.shape, E_shape[1])
    if dx_arr.shape != expected:
        raise ValueError(f"expected dx shape {expected}, got {dx_arr.shape}")
    dE = np.zeros(E_shape, dtype=np.float64)
    dE[tokens] += dx_arr
    return dE
