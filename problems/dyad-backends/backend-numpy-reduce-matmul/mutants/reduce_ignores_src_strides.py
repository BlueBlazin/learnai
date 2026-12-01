# BUG: reduce reads src as a contiguous slice from src.offset instead of using _view_positions(src).
# ruff: noqa: F821
import math

import numpy as np


class NumpyDevice:
    def reduce(self, op, dst, src):
        if 0 in src.shape:
            return
        ufunc = _REDUCE_UFUNCS[op]
        n = math.prod(src.shape) if src.shape else 1
        vals = src.buffer[src.offset : src.offset + n]
        dst_pos = _view_positions(dst)
        with np.errstate(all="ignore"):
            ufunc.at(dst.buffer, dst_pos, vals)
