# BUG: as_numpy_view passes element strides instead of byte strides (forgets to multiply by buf.dtype.itemsize).
import numpy as np


def as_numpy_view(view):
    buf, offset, shape, strides = view
    if 0 in shape:
        return np.empty(shape, dtype=buf.dtype)
    return np.lib.stride_tricks.as_strided(buf[offset:], shape=shape, strides=strides)
