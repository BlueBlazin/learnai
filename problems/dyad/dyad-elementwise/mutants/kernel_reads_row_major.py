# BUG: the binary kernel reads each operand cell after cell from its offset, as if every operand were contiguous: strides are ignored, also the stride 0 of a broadcast operand.
# ruff: noqa: F821
class PythonDevice:
    def binary(self, op, dst, a, b):
        f = BINARY_FUNCTIONS[op]
        out, x, y = dst.buffer, a.buffer, b.buffer
        for k, po in enumerate(strided_positions(dst)):
            value = f(x[a.offset + k], y[b.offset + k])
            try:
                out[po] = value
            except OverflowError:  # an int64 result out of range wraps around
                out[po] = _wrap_int64(value)
