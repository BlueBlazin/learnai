# BUG: the put_add kernel adds in a bool buffer as it does in an int64 one, so a cell that takes three trues holds the number 3 where a bool cell holds true or false.
# ruff: noqa: F821
class PythonDevice:
    def put_add(self, dst_buffer, positions, src):
        index, data = positions.buffer, src.buffer
        for pp, ps in zip(strided_positions(positions), strided_positions(src)):
            value = dst_buffer[index[pp]] + data[ps]
            try:
                dst_buffer[index[pp]] = value
            except OverflowError:  # an int64 result out of range wraps around
                dst_buffer[index[pp]] = _wrap_int64(value)
