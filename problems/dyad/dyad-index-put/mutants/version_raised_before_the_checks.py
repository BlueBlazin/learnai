# BUG: the version is raised at the start of the write, before the checks, so a call that is refused leaves _version one higher though nothing was written.
# ruff: noqa: F821
def _index_put(t, index, value, kernel):
    t._storage._version += 1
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
    getattr(device, kernel)(t._storage.buffer, positions._operand(), value._operand())
