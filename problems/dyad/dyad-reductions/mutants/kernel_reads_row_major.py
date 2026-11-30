# BUG: the kernel reads the source buffer in storage order from its offset instead of walking the source by its strides, so a transposed or stepped source is folded into the wrong cells.
# ruff: noqa: F821
class PythonDevice:
    def reduce(self, op, dst, src):
        f = BINARY_FUNCTIONS[op]
        out, data = dst.buffer, src.buffer
        # dst has stride 0 on the reduced axes, so po stays put while ps moves along them.
        for ps, po in enumerate(strided_positions(dst), src.offset):
            value = f(out[po], data[ps])
            try:
                out[po] = value
            except OverflowError:  # an int64 result out of range wraps around
                out[po] = _wrap_int64(value)
