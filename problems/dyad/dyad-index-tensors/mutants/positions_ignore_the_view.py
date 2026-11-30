# BUG: positions are computed as if the source were contiguous from position 0 (row-major strides, offset 0), so indexing a transposed, stepped, or offset view gathers the cells of the storage and not the elements of the view.
# ruff: noqa: F821
def _index_positions(source, indices):
    device = source._storage.device
    indexed = [d for d, ix in enumerate(indices) if ix is not None]
    try:
        index_shape = broadcast_shapes(*[indices[d].shape for d in indexed])
    except RuntimeError:
        shapes = ", ".join(str(list(indices[d].shape)) for d in indexed)
        raise IndexError(
            f"shape mismatch: indexing tensors could not be broadcast together with shapes {shapes}"
        ) from None
    adjacent = not indexed or indexed[-1] - indexed[0] + 1 == len(indexed)
    lead = indexed[0] if indexed and adjacent else 0  # the result axis where the index axes start
    whole = [d for d in range(source.ndim) if indices[d] is None]
    before, after = whole[:lead], whole[lead:]
    ndim = len(whole) + len(index_shape)
    positions = tensor(0, dtype=int64, device=device)
    strides = _contiguous_strides(source.shape)
    for d in indexed:
        term = indices[d] * strides[d]
        positions = positions + term.view(term.shape + (1,) * len(after))
    for axis, d in enumerate(before):
        positions = positions + _axis_positions(
            source.shape[d], strides[d], axis, ndim, device
        )
    for axis, d in enumerate(after, start=lead + len(index_shape)):
        positions = positions + _axis_positions(
            source.shape[d], strides[d], axis, ndim, device
        )
    return positions
