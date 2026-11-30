# BUG: the put_add kernel adds every value to the cell as it was before the call, so a repeated position ends with its old value plus the last value only.
# ruff: noqa: F821
class PythonDevice:
    def put_add(self, dst_buffer, positions, src):
        index, data = positions.buffer, src.buffer
        old = list(dst_buffer)
        for pp, ps in zip(strided_positions(positions), strided_positions(src)):
            value = old[index[pp]] + data[ps]
            try:
                dst_buffer[index[pp]] = value
            except OverflowError:
                dst_buffer[index[pp]] = _wrap_int64(value)
