# BUG: the reduce kernel stores the exact Python integer, so an int64 sum or product outside the range of int64 raises OverflowError where PyTorch wraps around.
# ruff: noqa: F821
class PythonDevice:
    def reduce(self, op, dst, src):
        f = BINARY_FUNCTIONS[op]
        out, data = dst.buffer, src.buffer
        for po, ps in zip(strided_positions(dst), strided_positions(src)):
            out[po] = f(out[po], data[ps])
