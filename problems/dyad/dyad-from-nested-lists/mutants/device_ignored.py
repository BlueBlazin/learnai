# BUG: dd.tensor always builds its storage on the default device and ignores the `device` argument.
# ruff: noqa: F821
def tensor(data, dtype=None, device=None):
    shape, flat = _flatten_nested(data)
    if dtype is None:
        dtype = max(map(_scalar_dtype, flat), key=lambda d: d.category, default=float32)
    if dtype is int64 and any(isinstance(v, int) and not -(2**63) <= v < 2**63 for v in flat):
        raise ValueError("Overflow when unpacking long long")
    if dtype is int64 and any(
        isinstance(v, float) and not -(2.0**63) <= v < 2.0**63 for v in flat
    ):
        raise RuntimeError("value cannot be converted to type int64 without overflow")
    return Tensor(Storage(_find_device(None), dtype, values=flat), shape)
