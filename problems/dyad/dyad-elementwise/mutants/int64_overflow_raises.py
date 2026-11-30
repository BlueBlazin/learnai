# BUG: the kernels store the exact Python integer, so an int64 result outside the range of int64 raises OverflowError where PyTorch wraps around.
# ruff: noqa: F821
class PythonDevice:
    def unary(self, op, dst, src):
        f = UNARY_FUNCTIONS[op]
        out, data = dst.buffer, src.buffer
        for po, ps in zip(strided_positions(dst), strided_positions(src)):
            out[po] = f(data[ps])

    def binary(self, op, dst, a, b):
        f = BINARY_FUNCTIONS[op]
        out, x, y = dst.buffer, a.buffer, b.buffer
        for po, pa, pb in zip(strided_positions(dst), strided_positions(a), strided_positions(b)):
            out[po] = f(x[pa], y[pb])
