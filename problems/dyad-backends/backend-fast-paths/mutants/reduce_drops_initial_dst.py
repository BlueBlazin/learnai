# BUG: FastNumpyDevice.reduce overwrites dst_arr with folded instead of combining with pre-existing dst values.
# ruff: noqa: F821
import numpy as np


class FastNumpyDevice:
    def reduce(self, op, dst, src):
        if 0 in src.shape:
            return
        dst_c, src_c = coalesce_axes((dst, src))
        shape = dst_c.shape
        reduced = tuple(d for d, (n, s) in enumerate(zip(shape, dst_c.strides)) if s == 0 and n > 1)
        kept_shape = tuple(n for d, n in enumerate(shape) if d not in reduced)
        kept_strides = tuple(s for d, s in enumerate(dst_c.strides) if d not in reduced)
        if not _is_non_overlapping_view(kept_shape, kept_strides):
            super().reduce(op, dst, src)
            return
        ufunc = _REDUCE_UFUNCS[op]
        src_arr = as_numpy_view(src_c)
        if dst.buffer is src.buffer:
            src_arr = src_arr.copy()
        dst_arr = as_numpy_view(dd.View(dst.buffer, dst.offset, kept_shape, kept_strides))
        with np.errstate(all="ignore"):
            folded = ufunc.reduce(src_arr, axis=reduced) if reduced else src_arr
            dst_arr[...] = folded
