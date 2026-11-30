# BUG: a negative axis is checked against the range and then returned as it is, so sum(-1) finds no axis named -1 among 0, 1, 2: the result keeps the full shape and cannot be expanded back over the tensor.
# ruff: noqa: F821
def _reduction_dims(dim, ndim):
    if dim is None or dim is _NO_DIM or (isinstance(dim, (tuple, list)) and len(dim) == 0):
        return tuple(range(ndim))
    dims = list(dim) if isinstance(dim, (tuple, list)) else [dim]
    wrapped = [_normalize_dim(d, ndim) for d in dims]
    for d in wrapped:
        if wrapped.count(d) > 1:
            raise RuntimeError(f"dim {d} appears multiple times in the list of dims")
    return tuple(sorted(dims)) if ndim else ()
