# BUG: the put_add kernel stores an int64 sum as it is, so a sum outside the range of int64 raises OverflowError where PyTorch wraps around.
# ruff: noqa: F821
class PythonDevice:
    def put_add(self, dst_buffer, positions, src):
        index, data = positions.buffer, src.buffer
        is_bool = dst_buffer.typecode == bool.typecode
        for pp, ps in zip(strided_positions(positions), strided_positions(src)):
            value = dst_buffer[index[pp]] + data[ps]
            dst_buffer[index[pp]] = value > 0 if is_bool else value
