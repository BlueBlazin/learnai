# BUG: unary reads a contiguous slice from src.offset instead of using _view_positions(src).
# ruff: noqa: F821
import math


class NumpyDevice:
    def unary(self, op, dst, src):
        if 0 in dst.shape:
            return
        n = math.prod(src.shape) if src.shape else 1
        vals = src.buffer[src.offset : src.offset + n]
        dst.buffer[_view_positions(dst)] = _np_unary(op, vals)
