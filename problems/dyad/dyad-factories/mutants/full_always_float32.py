# BUG: full is float32 unless dtype is given; PyTorch takes the dtype from the fill value, so full((2,), 3) is int64.
# ruff: noqa: F821
def full(size, fill_value, dtype=None, device=None):
    if not isinstance(size, (tuple, list)):
        raise TypeError("full(): argument 'size' must be tuple of ints")
    out = zeros(size, dtype=dtype or float32, device=device)
    _check_number(fill_value, out.dtype)
    out._storage.device.fill(out._operand(), fill_value)
    return out
