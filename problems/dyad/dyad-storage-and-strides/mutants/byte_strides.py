# BUG: dd.tensor gives the new tensor strides in bytes (element strides times the item size), as NumPy counts them; PyTorch and dyad count strides in elements.
# ruff: noqa: F821
def tensor(data, dtype=None, device=None):
    shape, flat = _flatten_nested(data)
    if dtype is None:
        dtype = max(map(_scalar_dtype, flat), key=lambda d: d.category, default=float32)
    strides = [stride * dtype.itemsize for stride in _contiguous_strides(shape)]
    return Tensor(Storage(_find_device(device), dtype, values=flat), shape, strides)
