# BUG: _np_unary returns None instead of raising ValueError on an unknown op name.
import numpy as np


def _np_unary(op, x):
    with np.errstate(all="ignore"):
        if op == "neg":
            return -x
        if op == "abs":
            return np.abs(x)
        if op == "exp":
            return np.exp(x)
        if op == "log":
            return np.log(x)
        if op == "sqrt":
            return np.sqrt(x)
        if op == "tanh":
            return np.tanh(x)
        if op == "logical_not":
            return np.logical_not(x)
        if op == "bitwise_not":
            return np.bitwise_not(x)
        if op == "isnan":
            return np.isnan(x)
    return None
