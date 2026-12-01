# BUG: binary updates dst element-by-element without gathering inputs first, corrupting overlapping views.
# ruff: noqa: F821
import numpy as np


class NumpyDevice:
    def binary(self, op, dst, a, b):
        if 0 in dst.shape:
            return
        pa = _view_positions(a)
        pb = _view_positions(b)
        pd = _view_positions(dst)
        for ia, ib, idst in zip(pa, pb, pd):
            val = _np_binary(op, np.array([a.buffer[ia]]), np.array([b.buffer[ib]]))
            dst.buffer[idst] = val[0]
