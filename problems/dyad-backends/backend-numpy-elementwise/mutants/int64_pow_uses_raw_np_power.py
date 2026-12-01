# BUG: _np_binary("pow") calls np.power directly on int64, raising ValueError on negative integer exponents.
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
            return np.power(x, y)
        if op == "maximum":
            return np.maximum(x, y)
        if op == "minimum":
            return np.minimum(x, y)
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
