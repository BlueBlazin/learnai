# BUG: an axis named twice is not refused: (0, -3) on three axes is read as the single axis 0, where PyTorch raises RuntimeError.
# ruff: noqa: F821
def _reduction_dims(dim, ndim):
    if dim is None or dim is _NO_DIM or (isinstance(dim, (tuple, list)) and len(dim) == 0):
        return tuple(range(ndim))
    dims = {_normalize_dim(d, ndim) for d in (dim if isinstance(dim, (tuple, list)) else (dim,))}
    return tuple(sorted(dims)) if ndim else ()
