# BUG: put reads positions.buffer contiguously instead of using _view_positions(positions).
# ruff: noqa: F821
import math


class NumpyDevice:
    def put(self, dst_buffer, positions, src):
        if 0 in positions.shape:
            return
        n = math.prod(positions.shape)
        idx = positions.buffer[positions.offset : positions.offset + n]
        vals = src.buffer[_view_positions(src)]
        dst_buffer[idx] = vals
