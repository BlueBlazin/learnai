# BUG: full writes its elements one at a time through the device's write, one device call per element, instead of one call of the fill kernel.
# ruff: noqa: F821
def full(size, fill_value, dtype=None, device=None):
    if not isinstance(size, (tuple, list)):
        raise TypeError("full(): argument 'size' must be tuple of ints")
    out = zeros(size, dtype=dtype or _scalar_dtype(fill_value), device=device)
    _check_number(fill_value, out.dtype)
    storage = out._storage
    for position in range(storage.size):
        storage.device.write(storage.buffer, position, fill_value)
    return out
