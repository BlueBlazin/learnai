# BUG: matmul writes into a contiguous slice of dst.buffer instead of using _view_positions(dst).
# ruff: noqa: F821
import numpy as np


class NumpyDevice:
    def matmul(self, dst, a, b):
        batches, n, m = a.shape
        p = b.shape[2]
        if batches == 0 or n == 0 or p == 0:
            return
        if m == 0:
            self.fill(dst, 0)
            return
        a_mat = a.buffer[_view_positions(a)].reshape(batches, n, m)
        b_mat = b.buffer[_view_positions(b)].reshape(batches, m, p)
        with np.errstate(all="ignore"):
            out = np.matmul(a_mat, b_mat)
        dst.buffer[dst.offset : dst.offset + batches * n * p] = out.ravel()
