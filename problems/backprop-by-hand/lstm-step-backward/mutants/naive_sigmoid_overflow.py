# BUG: computes sigmoid as 1 / (1 + np.exp(-x)), overflowing with RuntimeWarning at x = -1000.
import numpy as np


def sigmoid(x):
    x_arr = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-x_arr))
