# BUG: reduce resets dst cells to 0 before accumulating, breaking nonzero identities and pre-filled accumulators.
# ruff: noqa: F821
import numpy as np


class NumpyDevice:
    def reduce(self, op, dst, src):
        if 0 in src.shape:
            return
        ufunc = _REDUCE_UFUNCS[op]
        vals = src.buffer[_view_positions(src)]
        dst_pos = _view_positions(dst)
        dst.buffer[dst_pos] = 0
        with np.errstate(all="ignore"):
            ufunc.at(dst.buffer, dst_pos, vals)
