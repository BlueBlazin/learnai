# BUG: _view_positions starts from 0 instead of view.offset.
import numpy as np


def _view_positions(view):
    _, _, shape, strides = view
    if 0 in shape:
        return np.empty(0, dtype=np.intp)
    pos = np.array([0], dtype=np.intp)
    for size, stride in zip(shape, strides):
        step = np.arange(size, dtype=np.intp) * stride
        pos = (pos[:, None] + step[None, :]).ravel()
    return pos
