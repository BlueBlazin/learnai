# BUG: index tensors are required to have one shape and are not broadcast against each other: x[i_column, k_row] raises where PyTorch returns the grid of all pairs.
# ruff: noqa: F821
def _index_positions(source, indices):
    device = source._storage.device
    indexed = [d for d, ix in enumerate(indices) if ix is not None]
    index_shape = indices[indexed[0]].shape
    if any(indices[d].shape != index_shape for d in indexed):
        raise IndexError("shape mismatch: index tensors must have one shape")
    adjacent = indexed[-1] - indexed[0] + 1 == len(indexed)
    lead = indexed[0] if adjacent else 0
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
