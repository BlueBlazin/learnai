# BUG: the kernels write the results into the buffer of dst cell after cell from position 0: right for the new tensor of an operator, wrong for any other destination view.
# ruff: noqa: F821
class PythonDevice:
    def unary(self, op, dst, src):
        f = UNARY_FUNCTIONS[op]
        out, data = dst.buffer, src.buffer
        for po, ps in enumerate(strided_positions(src)):
            value = f(data[ps])
            try:
                out[po] = value
            except OverflowError:  # an int64 result out of range wraps around
                out[po] = _wrap_int64(value)

    def binary(self, op, dst, a, b):
        f = BINARY_FUNCTIONS[op]
        out, x, y = dst.buffer, a.buffer, b.buffer
        for po, (pa, pb) in enumerate(zip(strided_positions(a), strided_positions(b))):
            value = f(x[pa], y[pb])
            try:
                out[po] = value
            except OverflowError:  # an int64 result out of range wraps around
                out[po] = _wrap_int64(value)
