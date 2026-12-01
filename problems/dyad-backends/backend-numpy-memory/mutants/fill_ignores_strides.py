# BUG: fill writes a contiguous slice from dst.offset instead of using _view_positions(dst).
# ruff: noqa: F821
import math

import numpy as np


class NumpyDevice:
    def fill(self, dst, value):
        if 0 in dst.shape:
            return
        dtype = _DD_DTYPE[dst.buffer.dtype]
        n = math.prod(dst.shape) if dst.shape else 1
        with np.errstate(over="ignore"):
            dst.buffer[dst.offset : dst.offset + n] = dtype.python_type(value)
