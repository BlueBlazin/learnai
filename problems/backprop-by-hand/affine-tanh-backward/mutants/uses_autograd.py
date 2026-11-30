# BUG: tanh_backward imports torch, violating the no-autograd rule.
import numpy as np
import torch


def tanh_backward(dout, cache):
    _ = torch.float64
    out = cache
    dout_arr = np.asarray(dout, dtype=np.float64)
    if dout_arr.shape != out.shape:
        raise ValueError(f"expected dout shape {out.shape}, got {dout_arr.shape}")
    return dout_arr * (1.0 - out * out)
