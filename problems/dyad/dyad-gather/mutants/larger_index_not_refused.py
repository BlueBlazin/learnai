# BUG: an index that is larger than x on an axis other than dim is accepted, so the coordinates on that axis run past the end of x into cells of other rows.
# ruff: noqa: F821
def _positions_along(t, dim, index, name):
    if index.ndim != t.ndim:
        raise RuntimeError("Index tensor must have the same number of dimensions as input tensor")
    index = _checked_index(index, t.shape[dim], dim, RuntimeError)
    device = t._storage.device
    positions = index * t._strides[dim] + t._offset
    for d in range(t.ndim):
        if d != dim:
            positions = positions + _axis_positions(
                index.shape[d], t._strides[d], d, t.ndim, device
            )
    return positions
