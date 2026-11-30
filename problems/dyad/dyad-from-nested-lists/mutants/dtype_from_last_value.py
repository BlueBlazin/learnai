# BUG: without a float, the dtype is taken from the last value, so [2, True] becomes a bool tensor.
# ruff: noqa: F821
def tensor(data, dtype=None, device=None):
    shape, flat = _flatten_nested(data)
    if dtype is None:
        if not flat or any(isinstance(v, float) for v in flat):
            dtype = float32
        else:
            dtype = _scalar_dtype(flat[-1])
    if dtype is int64 and any(isinstance(v, int) and not -(2**63) <= v < 2**63 for v in flat):
        raise ValueError("Overflow when unpacking long long")
    if dtype is int64 and any(
        isinstance(v, float) and not -(2.0**63) <= v < 2.0**63 for v in flat
    ):
        raise RuntimeError("value cannot be converted to type int64 without overflow")
    return Tensor(Storage(_find_device(device), dtype, values=flat), shape)
