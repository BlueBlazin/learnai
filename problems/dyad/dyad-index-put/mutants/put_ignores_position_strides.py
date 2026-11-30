# BUG: the put kernel reads positions in row-major order from its offset and ignores its strides, so a positions view with another layout names the wrong cells.
# ruff: noqa: F821
class PythonDevice:
    def put(self, dst_buffer, positions, src):
        index, data = positions.buffer, src.buffer
        for count, ps in enumerate(strided_positions(src)):
            dst_buffer[index[positions.offset + count]] = data[ps]
