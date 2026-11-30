# BUG: the hits are found on a float32 copy of the tensor, so int64 values above 2**24 that differ by 1 compare equal and the first of them is reported.
# ruff: noqa: F821
def _arg_reduce(op, t, dim, keepdim):
    if dim is None:
        if t.numel() == 0:
            raise IndexError("Expected reduction dim to be specified for input.numel() == 0.")
        flat = _arg_reduce(op, t.reshape(-1), 0, False)
        return Tensor(flat._storage, (1,) * t.ndim) if keepdim else flat
    if t.ndim == 0:
        _normalize_dim(dim, 0)
        return zeros((), dtype=int64, device=t._storage.device)
    dim = _normalize_dim(dim, t.ndim)
    length = t.shape[dim]
    if length == 0:
        raise IndexError("Expected reduction dim to have non-zero size.")
    if not t.dtype.is_floating_point:
        t = t.to(float32)
    best = t.amax(dim, True) if op == "maximum" else t.amin(dim, True)
    hits = t == best
    if t.dtype.is_floating_point:
        hits = hits.logical_or(t.isnan())
    along = [1] * t.ndim
    along[dim] = length
    steps = arange(length, device=t._storage.device).view(along)
    return where(hits, steps, length).amin(dim, keepdim)
