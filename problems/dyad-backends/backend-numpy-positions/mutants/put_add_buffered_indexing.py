# BUG: put_add uses buffered fancy indexing (+=) instead of unbuffered np.add.at, dropping repeated updates.
# ruff: noqa: F821
import numpy as np


class NumpyDevice:
    def put_add(self, dst_buffer, positions, src):
        if 0 in positions.shape:
            return
        idx = positions.buffer[_view_positions(positions)]
        vals = src.buffer[_view_positions(src)]
        with np.errstate(over="ignore"):
            if dst_buffer.dtype == np.bool_:
                dst_buffer[idx] |= vals
            else:
                dst_buffer[idx] += vals
