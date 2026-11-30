# BUG: when a slice separates two index tensors the broadcast index axes are put where the first indexed axis was, as for adjacent ones; PyTorch puts them first.
# ruff: noqa: F821
def _index_positions(source, indices):
    device = source._storage.device
    indexed = [d for d, ix in enumerate(indices) if ix is not None]
    try:
        index_shape = broadcast_shapes(*[indices[d].shape for d in indexed])
    except RuntimeError:
        raise IndexError("shape mismatch: indexing tensors could not be broadcast together") from None
    lead = indexed[0]
    whole = [d for d in range(source.ndim) if indices[d] is None]
    before, after = whole[:lead], whole[lead:]
    ndim = len(whole) + len(index_shape)
    positions = tensor(source._offset, dtype=int64, device=device)
    strides = source._strides
    for d in indexed:
        term = indices[d] * strides[d]
        positions = positions + term.view(term.shape + (1,) * len(after))
    for axis, d in enumerate(before):
        positions = positions + _axis_positions(source.shape[d], strides[d], axis, ndim, device)
    for axis, d in enumerate(after, start=lead + len(index_shape)):
        positions = positions + _axis_positions(source.shape[d], strides[d], axis, ndim, device)
    return positions
