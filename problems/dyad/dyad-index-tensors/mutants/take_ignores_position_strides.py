# BUG: the take kernel reads the positions in storage order from their offset and ignores their strides, so positions that are transposed, stepped, or expanded pick the wrong elements.
# ruff: noqa: F821
class PythonDevice:
    def take(self, dst, src_buffer, positions):
        out, index = dst.buffer, positions.buffer
        for count, po in enumerate(strided_positions(dst)):
            out[po] = src_buffer[index[positions.offset + count]]
