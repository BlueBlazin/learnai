# BUG: take writes into dst.buffer contiguously instead of using _view_positions(dst).
# ruff: noqa: F821
import math


class NumpyDevice:
    def take(self, dst, src_buffer, positions):
        if 0 in dst.shape:
            return
        n = math.prod(dst.shape)
        idx = positions.buffer[_view_positions(positions)]
        dst.buffer[dst.offset : dst.offset + n] = src_buffer[idx]
