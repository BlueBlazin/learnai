# BUG: zeros runs the fill kernel with 0 over a buffer that allocate has already zeroed: one loop over the storage for nothing.
# ruff: noqa: F821
import math


def zeros(*size, dtype=None, device=None):
    size = _unpack(size)
    if any(n < 0 for n in size):
        raise RuntimeError("zeros: Dimension size must be non-negative.")
    storage = Storage(_find_device(device), dtype or float32, size=math.prod(size))
    out = Tensor(storage, size)
    storage.device.fill(out._operand(), 0)
    return out
