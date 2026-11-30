# BUG: the where kernel reads condition, a, and b cell after cell from their offsets, as if every operand were contiguous: strides are ignored, also the stride 0 of a broadcast operand.
# ruff: noqa: F821
class PythonDevice(Device):
    def where(self, dst, condition, a, b):
        out, c, x, y = dst.buffer, condition.buffer, a.buffer, b.buffer
        for k, po in enumerate(strided_positions(dst)):
            out[po] = x[a.offset + k] if c[condition.offset + k] else y[b.offset + k]
