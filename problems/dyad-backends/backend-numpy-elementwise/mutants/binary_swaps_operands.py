# BUG: binary swaps its operand order (evaluates op(b, a) instead of op(a, b)).
# ruff: noqa: F821


class NumpyDevice:
    def binary(self, op, dst, a, b):
        if 0 in dst.shape:
            return
        x = a.buffer[_view_positions(a)]
        y = b.buffer[_view_positions(b)]
        dst.buffer[_view_positions(dst)] = _np_binary(op, y, x)
