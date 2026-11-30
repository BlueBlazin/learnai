# BUG: a tensor value of another dtype is cast to the dtype of x and written, where PyTorch raises RuntimeError.
# ruff: noqa: F821
def _index_put(t, index, value, kernel):
    source, indices = _split_index(t, index)
    positions = _index_positions(source, indices)
    value = value.to(t.dtype)
    device = _common_device(t, value)
    _check_no_overlap(
        t, value, *[item for item in index if isinstance(item, Tensor) and item.dtype is int64]
    )
    try:
        value = value.expand(positions.shape)
    except RuntimeError:
        raise RuntimeError(
            f"shape mismatch: value tensor of shape {list(value.shape)} cannot be broadcast "
            f"to indexing result of shape {list(positions.shape)}"
        ) from None
    getattr(device, kernel)(t._storage.buffer, positions._operand(), value._operand())
    t._storage._version += 1
