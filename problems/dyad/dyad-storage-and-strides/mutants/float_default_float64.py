# BUG: a Python float is given float64, Python's own float width; PyTorch's default float dtype is float32.
# ruff: noqa: F821
def _scalar_dtype(value):
    if isinstance(value, builtins.bool):
        return bool
    if isinstance(value, int):
        return int64
    if isinstance(value, float):
        return float64
    raise TypeError(f"expected a bool, an int, or a float, but got {type(value).__name__}")
