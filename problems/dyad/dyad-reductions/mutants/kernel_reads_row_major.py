# BUG: the kernel reads the source buffer in storage order from its offset instead of walking the source by its strides, so a transposed or stepped source is folded into the wrong cells.
# ruff: noqa: F821
class PythonDevice:
    def reduce(self, op, dst, src):
        f = BINARY_FUNCTIONS[op]
        out, data = dst.buffer, src.buffer
        for step, po in enumerate(strided_positions(dst)):
            out[po] = f(out[po], data[src.offset + step])
