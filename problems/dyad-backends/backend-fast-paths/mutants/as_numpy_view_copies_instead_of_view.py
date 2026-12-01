# BUG: as_numpy_view materializes a copy via _view_positions instead of returning a zero-copy view.
# ruff: noqa: F821
import numpy as np


def as_numpy_view(view):
    buf, _, shape, _ = view
    if 0 in shape:
        return np.empty(shape, dtype=buf.dtype)
    return buf[_view_positions(view)].reshape(shape).copy()
