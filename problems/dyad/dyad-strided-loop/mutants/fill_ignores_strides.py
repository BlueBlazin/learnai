# BUG: fill writes numel consecutive cells from the offset of dst and ignores its strides.
# ruff: noqa: F821
import math


class PythonDevice:
    def fill(self, dst, value):
        out = dst.buffer
        value = _PYTHON_TYPE[out.typecode](value)
        for position in range(dst.offset, dst.offset + math.prod(dst.shape)):
            out[position] = value
