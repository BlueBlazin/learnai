# BUG: reduce uses np.fmax.at for maximum, ignoring NaN instead of propagating NaN.
# ruff: noqa: F821
import numpy as np


class NumpyDevice:
    def reduce(self, op, dst, src):
        if 0 in src.shape:
            return
        ufunc = np.fmax if op == "maximum" else _REDUCE_UFUNCS[op]
        vals = src.buffer[_view_positions(src)]
        dst_pos = _view_positions(dst)
        with np.errstate(all="ignore"):
            ufunc.at(dst.buffer, dst_pos, vals)
