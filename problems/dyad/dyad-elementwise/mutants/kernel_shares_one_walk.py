# BUG: the kernels walk dst and use its positions for every operand, so an operand with another offset or other strides is read at the wrong cells.
# ruff: noqa: F821
class PythonDevice(Device):
    def unary(self, op, dst, src):
        f = UNARY_FUNCTIONS[op]
        out, data = dst.buffer, src.buffer
        for position in strided_positions(dst):
            out[position] = f(data[position])

    def binary(self, op, dst, a, b):
        f = BINARY_FUNCTIONS[op]
        out, x, y = dst.buffer, a.buffer, b.buffer
        for position in strided_positions(dst):
            out[position] = f(x[position], y[position])
