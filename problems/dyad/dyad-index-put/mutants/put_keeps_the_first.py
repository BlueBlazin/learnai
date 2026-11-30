# BUG: the put kernel skips a position it has already written, so a repeated position keeps the first value where the contract of the device says the last.
# ruff: noqa: F821
class PythonDevice:
    def put(self, dst_buffer, positions, src):
        index, data = positions.buffer, src.buffer
        seen = set()
        for pp, ps in zip(strided_positions(positions), strided_positions(src)):
            if index[pp] not in seen:
                seen.add(index[pp])
                dst_buffer[index[pp]] = data[ps]
