# BUG: the broadcast index axes always come first in the result, also when the indexed axes are adjacent, where PyTorch leaves them in place: y[:, i, k] gets shape (6, 2, 5) and not (2, 6, 5).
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
    lead = 0
    whole = [d for d in range(source.ndim) if indices[d] is None]
    before, after = whole[:lead], whole[lead:]
    ndim = len(whole) + len(index_shape)
    positions = tensor(source._offset, dtype=int64, device=device)
    for d in indexed:
        term = indices[d] * source._strides[d]
        positions = positions + term.view(term.shape + (1,) * len(after))
    for axis, d in enumerate(before):
        positions = positions + _axis_positions(
            source.shape[d], source._strides[d], axis, ndim, device
        )
    for axis, d in enumerate(after, start=lead + len(index_shape)):
        positions = positions + _axis_positions(
            source.shape[d], source._strides[d], axis, ndim, device
        )
    return positions
