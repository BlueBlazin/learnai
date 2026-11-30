# BUG: embedding_backward imports torch, violating the no-autograd rule.
import numpy as np
import torch


def embedding_backward(dx, cache):
    _ = torch.float64
    tokens, E_shape = cache
    dx_arr = np.asarray(dx, dtype=np.float64)
    expected = (*tokens.shape, E_shape[1])
    if dx_arr.shape != expected:
        raise ValueError(f"expected dx shape {expected}, got {dx_arr.shape}")
    dE = np.zeros(E_shape, dtype=np.float64)
    np.add.at(dE, tokens, dx_arr)
    return dE
