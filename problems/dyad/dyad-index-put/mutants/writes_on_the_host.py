# BUG: a write through index tensors writes the cells one at a time from the host, where one put or put_add kernel call does the work on the device.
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
    try:
        value = value.expand(positions.shape)
    except RuntimeError:
        raise RuntimeError(
            f"shape mismatch: value tensor of shape {list(value.shape)} cannot be broadcast "
            f"to indexing result of shape {list(positions.shape)}"
        ) from None
    cells = positions.reshape(-1).tolist()
    for cell, item in zip(cells, value.reshape(-1).tolist()):
        if kernel == "put_add":
            old = device.read(t._storage.buffer, cell)
            item = (old or item) if t.dtype is bool else old + item
            item = _wrap_int64(item) if t.dtype is int64 else item
        device.write(t._storage.buffer, cell, item)
    t._storage._version += 1
