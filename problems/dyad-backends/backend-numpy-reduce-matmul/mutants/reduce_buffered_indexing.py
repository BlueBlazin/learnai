# BUG: reduce uses buffered fancy indexing instead of unbuffered ufunc.at, losing repeated-index updates.
# ruff: noqa: F821
import numpy as np


class NumpyDevice:
    def reduce(self, op, dst, src):
        if 0 in src.shape:
            return
        ufunc = _REDUCE_UFUNCS[op]
        vals = src.buffer[_view_positions(src)]
        dst_pos = _view_positions(dst)
        with np.errstate(all="ignore"):
            dst.buffer[dst_pos] = ufunc(dst.buffer[dst_pos], vals)
