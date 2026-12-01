# BUG: put reads src.buffer contiguously instead of using _view_positions(src).
# ruff: noqa: F821
import math


class NumpyDevice:
    def put(self, dst_buffer, positions, src):
        if 0 in positions.shape:
            return
        idx = positions.buffer[_view_positions(positions)]
        n = math.prod(src.shape)
        vals = src.buffer[src.offset : src.offset + n]
        dst_buffer[idx] = vals
