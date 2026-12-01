# BUG: _np_binary("minimum") uses np.fmin, ignoring NaN instead of propagating NaN.
import numpy as np


def _np_binary(op, x, y):
    with np.errstate(all="ignore"):
        if op == "add":
            return x + y
        if op == "sub":
            return x - y
        if op == "mul":
            return x * y
        if op == "div":
            return np.divide(x, y)
        if op == "pow":
            if x.dtype == np.int64:
                pos_pow = np.power(x, np.maximum(y, 0))
                neg_pow = np.where(
                    x == 1,
                    1,
                    np.where(x == -1, np.where((y & 1) == 0, 1, -1), 0),
                )
                return np.where(y < 0, neg_pow, pos_pow).astype(np.int64)
            return np.power(x, y)
        if op == "maximum":
            return np.maximum(x, y)
        if op == "minimum":
            return np.fmin(x, y)
        if op == "eq":
            return x == y
        if op == "ne":
            return x != y
        if op == "lt":
            return x < y
        if op == "le":
            return x <= y
        if op == "gt":
            return x > y
        if op == "ge":
            return x >= y
        if op == "logical_and":
            return np.logical_and(x, y)
        if op == "logical_or":
            return np.logical_or(x, y)
        if op == "logical_xor":
            return np.logical_xor(x, y)
        if op == "bitwise_and":
            return np.bitwise_and(x, y)
        if op == "bitwise_or":
            return np.bitwise_or(x, y)
        if op == "bitwise_xor":
            return np.bitwise_xor(x, y)
    raise ValueError(f"unknown binary op: {op!r}")
