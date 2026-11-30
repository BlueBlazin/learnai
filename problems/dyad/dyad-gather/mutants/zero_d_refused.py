# BUG: a 0-d tensor is not counted as one axis of one element: a 0-d index for a 1-D x is refused for its number of axes, and a 0-d x has no axis to take a size from.
# ruff: noqa: F821
def _positions_along(t, dim, index, name, error=RuntimeError):
    shape = index.shape
    if index.ndim != t.ndim:
        raise RuntimeError("Index tensor must have the same number of dimensions as input tensor")
    for d in range(t.ndim):
        if d != dim and index.shape[d] > t.shape[d]:
            raise RuntimeError(
                f"Size does not match at dimension {d} expected {name} {list(index.shape)} to be "
                f"no larger than self {list(t.shape)} apart from dimension {dim}"
            )
    index = _checked_index(index, t.shape[dim], dim, error)
    device = t._storage.device
    positions = index * t._strides[dim] + t._offset
    for d in range(t.ndim):
        if d != dim:
            positions = positions + _axis_positions(
                index.shape[d], t._strides[d], d, t.ndim, device
            )
    return positions.reshape(shape)
