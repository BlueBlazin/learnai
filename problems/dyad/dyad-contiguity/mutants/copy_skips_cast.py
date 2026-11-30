# BUG: copy stores each source element as it was read, without the cast to the dtype of dst, so a float copied into an int64 or bool buffer is refused by the array.
# ruff: noqa: F821
class PythonDevice:
    def copy(self, dst, src):
        out, data = dst.buffer, src.buffer
        for po, ps in zip(strided_positions(dst), strided_positions(src)):
            out[po] = data[ps]
