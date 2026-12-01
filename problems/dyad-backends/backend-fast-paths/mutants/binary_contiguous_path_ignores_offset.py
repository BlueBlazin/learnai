# BUG: FastNumpyDevice.binary contiguous fast path ignores operand offsets, slicing from index 0.
# ruff: noqa: F821
import math


class FastNumpyDevice:
    def binary(self, op, dst, a, b):
        if 0 in dst.shape:
            return
        if is_contiguous(dst) and is_contiguous(a) and is_contiguous(b):
            n = math.prod(dst.shape)
            dst.buffer[:n] = _np_binary(op, a.buffer[:n], b.buffer[:n])
            return
        dst_c, a_c, b_c = coalesce_axes((dst, a, b))
        if not _is_non_overlapping_view(dst_c.shape, dst_c.strides):
            super().binary(op, dst, a, b)
            return
        a_arr = as_numpy_view(a_c)
        b_arr = as_numpy_view(b_c)
        dst_arr = as_numpy_view(dst_c)
        dst_arr[...] = _np_binary(op, a_arr, b_arr)
