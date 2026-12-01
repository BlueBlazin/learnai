# BUG: take reads positions.buffer contiguously instead of using _view_positions(positions).
# ruff: noqa: F821
import math


class NumpyDevice:
    def take(self, dst, src_buffer, positions):
        if 0 in dst.shape:
            return
        n = math.prod(positions.shape)
        idx = positions.buffer[positions.offset : positions.offset + n]
        dst.buffer[_view_positions(dst)] = src_buffer[idx]
