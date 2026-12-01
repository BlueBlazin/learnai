# BUG: _view_positions assumes contiguous row-major layout and ignores view.strides.
import math

import numpy as np


def _view_positions(view):
    _, offset, shape, _ = view
    if 0 in shape:
        return np.empty(0, dtype=np.intp)
    n = math.prod(shape) if shape else 1
    return offset + np.arange(n, dtype=np.intp)
