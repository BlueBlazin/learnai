# BUG: tanh_backward returns (1 - out^2) without multiplying by upstream dout.
import numpy as np


def tanh_backward(dout, cache):
    out = cache
    dout_arr = np.asarray(dout, dtype=np.float64)
    if dout_arr.shape != out.shape:
        raise ValueError(f"expected dout shape {out.shape}, got {dout_arr.shape}")
    return 1.0 - out * out
