# BUG: a tensor value must have exactly the shape of x[index], so a row assigned to several rows is refused where PyTorch expands it.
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
    _check_no_overlap(
        t, value, *[item for item in index if isinstance(item, Tensor) and item.dtype is int64]
    )
    if value.ndim > 0 and value.shape != positions.shape:
        raise RuntimeError("shape mismatch: value tensor must have the shape of the indexing result")
    value = value.expand(positions.shape)
    getattr(device, kernel)(t._storage.buffer, positions._operand(), value._operand())
    t._storage._version += 1
