# BUG: put_add uses logical XOR instead of logical OR on bool buffers (True + True becomes False).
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
                np.logical_xor.at(dst_buffer, idx, vals)
            else:
                np.add.at(dst_buffer, idx, vals)
