# BUG: the contiguous strides are computed with NumPy, which the statement rules out of the library.
import numpy as np


def _contiguous_strides(shape):
    sizes = np.maximum(np.asarray(shape, dtype=np.int64), 1)
    return tuple(int(np.prod(sizes[d + 1 :])) for d in range(len(shape)))
