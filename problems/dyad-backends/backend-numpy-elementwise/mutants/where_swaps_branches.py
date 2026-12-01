# BUG: where swaps its a and b branches (selects b where condition is True).
# ruff: noqa: F821
import numpy as np


class NumpyDevice:
    def where(self, dst, condition, a, b):
        if 0 in dst.shape:
            return
        c = condition.buffer[_view_positions(condition)]
        x = a.buffer[_view_positions(a)]
        y = b.buffer[_view_positions(b)]
        dst.buffer[_view_positions(dst)] = np.where(c, y, x)
