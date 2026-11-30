# BUG: the first source element that reaches a destination cell replaces what the cell held, so the start value the front end stored there is lost: right for a sum from 0, wrong for any other start value.
# ruff: noqa: F821
class PythonDevice:
    def reduce(self, op, dst, src):
        f = BINARY_FUNCTIONS[op]
        out, data = dst.buffer, src.buffer
        seen = set()
        # dst has stride 0 on the reduced axes, so po stays put while ps moves along them.
        for po, ps in zip(strided_positions(dst), strided_positions(src)):
            value = f(out[po], data[ps]) if po in seen else data[ps]
            seen.add(po)
            try:
                out[po] = value
            except OverflowError:  # an int64 result out of range wraps around
                out[po] = _wrap_int64(value)
