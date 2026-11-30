# BUG: without a float, the dtype is taken from the last value, so [2, True] becomes a bool tensor.
# ruff: noqa: F821
def tensor(data, dtype=None, device=None):
    shape, flat = _flatten_nested(data)
    if dtype is None:
        if not flat or any(isinstance(v, float) for v in flat):
            dtype = float32
        else:
            dtype = _scalar_dtype(flat[-1])
    return Tensor(Storage(_find_device(device), dtype, values=flat), shape)
