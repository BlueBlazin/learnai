# BUG: the take kernel writes the gathered elements in row-major order from the offset of dst and ignores its strides, so a destination with another layout gets its values in the wrong cells.
# ruff: noqa: F821
class PythonDevice:
    def take(self, dst, src_buffer, positions):
        out, index = dst.buffer, positions.buffer
        for count, pp in enumerate(strided_positions(positions)):
            out[dst.offset + count] = src_buffer[index[pp]]
