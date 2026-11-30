# BUG: an index that is larger than x on an axis other than dim is accepted, so the coordinates on that axis run past the end of x into cells of other rows.
# ruff: noqa: F821
def _positions_along(t, dim, index, name, error=RuntimeError):
    shape = index.shape
    t = t.reshape(1) if t.ndim == 0 else t
    index = index.reshape(1) if index.ndim == 0 else index
    if index.ndim != t.ndim:
        raise RuntimeError("Index tensor must have the same number of dimensions as input tensor")
    index = _checked_index(index, t.shape[dim], dim, error)
    device = t._storage.device
    positions = index * t._strides[dim] + t._offset
    for d in range(t.ndim):
        if d != dim:
            positions = positions + _axis_positions(
                index.shape[d], t._strides[d], d, t.ndim, device
            )
    return positions.reshape(shape)
