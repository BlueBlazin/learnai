# BUG: the put kernel reads src in row-major order from its offset and ignores its strides, so a src that is transposed, stepped, or expanded sends the wrong values.
# ruff: noqa: F821
class PythonDevice:
    def put(self, dst_buffer, positions, src):
        index, data = positions.buffer, src.buffer
        for count, pp in enumerate(strided_positions(positions)):
            dst_buffer[index[pp]] = data[src.offset + count]
