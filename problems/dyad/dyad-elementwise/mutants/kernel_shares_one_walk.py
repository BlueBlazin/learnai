# BUG: the kernels walk dst and use its positions for every operand, so an operand with another offset or other strides is read at the wrong cells.
# ruff: noqa: F821
class PythonDevice:
    def unary(self, op, dst, src):
        f = UNARY_FUNCTIONS[op]
        out, data = dst.buffer, src.buffer
        for po in strided_positions(dst):
            value = f(data[po])
            try:
                out[po] = value
            except OverflowError:  # an int64 result out of range wraps around
                out[po] = _wrap_int64(value)

    def binary(self, op, dst, a, b):
        f = BINARY_FUNCTIONS[op]
        out, x, y = dst.buffer, a.buffer, b.buffer
        for po in strided_positions(dst):
            value = f(x[po], y[po])
            try:
                out[po] = value
            except OverflowError:  # an int64 result out of range wraps around
                out[po] = _wrap_int64(value)
