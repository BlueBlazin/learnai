# BUG: tanh_backward omits explicit shape validation, letting broadcastable dout pass silently.
import numpy as np


def tanh_backward(dout, cache):
    out = cache
    dout_arr = np.asarray(dout, dtype=np.float64)
    return dout_arr * (1.0 - out * out)
