# BUG: put_add overwrites dst_buffer[idx] instead of accumulating.
# ruff: noqa: F821


class NumpyDevice:
    def put_add(self, dst_buffer, positions, src):
        if 0 in positions.shape:
            return
        idx = positions.buffer[_view_positions(positions)]
        vals = src.buffer[_view_positions(src)]
        dst_buffer[idx] = vals
