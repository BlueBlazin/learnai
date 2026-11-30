# BUG: the kernel stores the source element instead of folding it into the destination, so each result cell ends up holding the last element that maps to it.
# ruff: noqa: F821
class PythonDevice:
    def reduce(self, op, dst, src):
        out, data = dst.buffer, src.buffer
        # dst has stride 0 on the reduced axes, so po stays put while ps moves along them.
        for po, ps in zip(strided_positions(dst), strided_positions(src)):
            out[po] = data[ps]
