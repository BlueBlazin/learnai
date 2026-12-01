# BUG: put_add reads src.buffer contiguously instead of using _view_positions(src).
# ruff: noqa: F821
import math

import numpy as np


class NumpyDevice:
    def put_add(self, dst_buffer, positions, src):
        if 0 in positions.shape:
            return
        idx = positions.buffer[_view_positions(positions)]
        n = math.prod(src.shape)
        vals = src.buffer[src.offset : src.offset + n]
        with np.errstate(over="ignore"):
            if dst_buffer.dtype == np.bool_:
                np.logical_or.at(dst_buffer, idx, vals)
            else:
                np.add.at(dst_buffer, idx, vals)
