# BUG: without dim the tensor is "flattened" by laying a 1-D record over its storage, so the index counts storage cells and not the elements in row-major order; right only for a contiguous tensor.
# ruff: noqa: F821
def _arg_reduce(op, t, dim, keepdim):
    if dim is None:
        if t.numel() == 0:
            raise IndexError("Expected reduction dim to be specified for input.numel() == 0.")
        cells = t.contiguous()
        if t._storage.size == t.numel():
            cells = Tensor(t._storage, (t.numel(),))
        flat = _arg_reduce(op, cells.reshape(-1), 0, False)
        return Tensor(flat._storage, (1,) * t.ndim) if keepdim else flat
    if t.ndim == 0:
        _normalize_dim(dim, 0)
        return zeros((), dtype=int64, device=t._storage.device)
    dim = _normalize_dim(dim, t.ndim)
    length = t.shape[dim]
    if length == 0:
        raise IndexError("Expected reduction dim to have non-zero size.")
    best = t.amax(dim, True) if op == "maximum" else t.amin(dim, True)
    hits = t == best
    if t.dtype.is_floating_point:
        hits = hits.logical_or(t != t)  # noqa: PLR0124
    along = [1] * t.ndim
    along[dim] = length
    steps = arange(length, device=t._storage.device).view(along)
    return where(hits, steps, length).amin(dim, keepdim)
