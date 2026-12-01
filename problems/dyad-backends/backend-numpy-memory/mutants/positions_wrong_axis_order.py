# BUG: _view_positions expands axes in reversed (column-major) order instead of row-major order.
import numpy as np


def _view_positions(view):
    _, offset, shape, strides = view
    if 0 in shape:
        return np.empty(0, dtype=np.intp)
    pos = np.array([offset], dtype=np.intp)
    for size, stride in zip(reversed(shape), reversed(strides)):
        step = np.arange(size, dtype=np.intp) * stride
        pos = (pos[:, None] + step[None, :]).ravel()
    return pos
