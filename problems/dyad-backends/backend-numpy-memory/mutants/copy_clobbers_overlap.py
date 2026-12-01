# BUG: copy writes element-by-element directly into dst.buffer without reading src first, clobbering overlaps.
# ruff: noqa: F821
import numpy as np


class NumpyDevice:
    def copy(self, dst, src):
        if 0 in dst.shape:
            return
        src_pos = _view_positions(src)
        dst_pos = _view_positions(dst)
        dst_dt = dst.buffer.dtype
        with np.errstate(all="ignore"):
            for sp, dp in zip(src_pos, dst_pos):
                dst.buffer[dp] = src.buffer[sp].astype(dst_dt)
