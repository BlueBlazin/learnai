# BUG: a negative index is wrapped as in x[index], so gather(1, [[-1]]) reads the last column where PyTorch raises.
# ruff: noqa: F821
def _positions_along(t, dim, index, name, error=RuntimeError):
    shape = index.shape
    t = t.reshape(1) if t.ndim == 0 else t
    index = index.reshape(1) if index.ndim == 0 else index
    if index.ndim != t.ndim:
        raise RuntimeError("Index tensor must have the same number of dimensions as input tensor")
    for d in range(t.ndim):
        if d != dim and index.shape[d] > t.shape[d]:
            raise RuntimeError(
                f"Size does not match at dimension {d} expected {name} {list(index.shape)} to be "
                f"no larger than self {list(t.shape)} apart from dimension {dim}"
            )
    index = _checked_index(index, t.shape[dim], dim, error, wrap=True)
    device = t._storage.device
    positions = index * t._strides[dim] + t._offset
    for d in range(t.ndim):
        if d != dim:
            positions = positions + _axis_positions(
                index.shape[d], t._strides[d], d, t.ndim, device
            )
    return positions.reshape(shape)
