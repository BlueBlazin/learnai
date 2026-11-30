# BUG: the written value and the index tensors are not checked for overlap with x, so x[i] = x[0] reads cells of x while it writes them, where PyTorch raises RuntimeError.
# ruff: noqa: F821
def _index_put(t, index, value, kernel):
    source, indices = _split_index(t, index)
    positions = _index_positions(source, indices)
    if value.dtype is not t.dtype:
        raise RuntimeError(
            "Index put requires the source and destination dtypes match, got "
            f"{t.dtype.name} for the destination and {value.dtype.name} for the source."
        )
    device = _common_device(t, value)
    try:
        value = value.expand(positions.shape)
    except RuntimeError:
        raise RuntimeError(
            f"shape mismatch: value tensor of shape {list(value.shape)} cannot be broadcast "
            f"to indexing result of shape {list(positions.shape)}"
        ) from None
    getattr(device, kernel)(t._storage.buffer, positions._operand(), value._operand())
    t._storage._version += 1
