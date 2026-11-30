# BUG: the number of axes of index is not compared with that of x: an index with fewer axes fails inside the arithmetic with another exception, and one with more axes is read as if the extra axes were not there.
# ruff: noqa: F821
def _positions_along(t, dim, index, name, error=RuntimeError):
    shape = index.shape
    t = t.reshape(1) if t.ndim == 0 else t
    index = index.reshape(1) if index.ndim == 0 else index
    for d in range(min(t.ndim, index.ndim)):
        if d != dim and index.shape[d] > t.shape[d]:
            raise RuntimeError(
                f"Size does not match at dimension {d} expected {name} {list(index.shape)} to be "
                f"no larger than self {list(t.shape)} apart from dimension {dim}"
            )
    index = _checked_index(index, t.shape[dim], dim, error)
    device = t._storage.device
    positions = index * t._strides[dim] + t._offset
    for d in range(min(t.ndim, index.ndim)):
        if d != dim:
            positions = positions + _axis_positions(
                index.shape[d], t._strides[d], d, index.ndim, device
            )
    return positions.reshape(shape)
