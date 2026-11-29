# BUG: zeros refuses a negative number of elements, not a negative size, so zeros(-2, -3) and zeros(-1, 0) return tensors.
# ruff: noqa: F821
import math


def zeros(*size, dtype=None, device=None):
    size = _unpack(size)
    count = math.prod(size)
    if count < 0:
        raise RuntimeError("zeros: Dimension size must be non-negative.")
    storage = Storage(_find_device(device), dtype or float32, size=count)
    return Tensor(storage, size)
