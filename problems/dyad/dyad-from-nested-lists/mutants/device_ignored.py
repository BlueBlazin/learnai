# BUG: dd.tensor always builds its storage on the default device and ignores the `device` argument.
# ruff: noqa: F821
def tensor(data, dtype=None, device=None):
    shape, flat = _flatten_nested(data)
    if dtype is None:
        dtype = max(map(_scalar_dtype, flat), key=lambda d: d.category, default=float32)
    return Tensor(Storage(_find_device(None), dtype, values=flat), shape)
