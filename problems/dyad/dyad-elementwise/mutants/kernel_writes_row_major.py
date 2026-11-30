# BUG: the kernels write the results into the buffer of dst cell after cell from position 0: right for the new tensor of an operator, wrong for any other destination view.
# ruff: noqa: F821
class PythonDevice(Device):
    def unary(self, op, dst, src):
        f = UNARY_FUNCTIONS[op]
        out, data = dst.buffer, src.buffer
        for k, ps in enumerate(strided_positions(src)):
            out[k] = f(data[ps])

    def binary(self, op, dst, a, b):
        f = BINARY_FUNCTIONS[op]
        out, x, y = dst.buffer, a.buffer, b.buffer
        for k, (pa, pb) in enumerate(zip(strided_positions(a), strided_positions(b))):
            out[k] = f(x[pa], y[pb])
