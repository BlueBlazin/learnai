# BUG: FastNumpyDevice.binary only accelerates all-contiguous operands and falls back to super() for broadcast views.
# ruff: noqa: F821
import math


class FastNumpyDevice:
    def binary(self, op, dst, a, b):
        if 0 in dst.shape:
            return
        if is_contiguous(dst) and is_contiguous(a) and is_contiguous(b):
            n = math.prod(dst.shape)
            dst.buffer[dst.offset : dst.offset + n] = _np_binary(
                op,
                a.buffer[a.offset : a.offset + n],
                b.buffer[b.offset : b.offset + n],
            )
            return
        super().binary(op, dst, a, b)
