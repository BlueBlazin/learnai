# BUG: the first source element that reaches a destination cell replaces what the cell held, so the start value the front end stored there is lost: right for a sum from 0, wrong for any other start value.
# ruff: noqa: F821
class PythonDevice:
    def reduce(self, op, dst, src):
        f = BINARY_FUNCTIONS[op]
        out, data = dst.buffer, src.buffer
        seen = set()
        for po, ps in zip(strided_positions(dst), strided_positions(src)):
            out[po] = f(out[po], data[ps]) if po in seen else data[ps]
            seen.add(po)
