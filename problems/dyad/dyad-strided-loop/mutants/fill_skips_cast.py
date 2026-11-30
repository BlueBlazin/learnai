# BUG: fill stores the value as it was given, without the cast that write applies, so a float into an int64 or bool buffer is refused by the array.
# ruff: noqa: F821
class PythonDevice:
    def fill(self, dst, value):
        out = dst.buffer
        for position in strided_positions(dst):
            out[position] = value
