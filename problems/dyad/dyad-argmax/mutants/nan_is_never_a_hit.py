# BUG: the hits are only `t == best`, which is false at a nan, so a slice that holds a nan has no hit and its "index" is the length of the axis.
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
    best = t.amax(dim, True) if op == "maximum" else t.amin(dim, True)
    hits = t == best
    along = [1] * t.ndim
    along[dim] = length
    steps = arange(length, device=t._storage.device).view(along)
    return where(hits, steps, length).amin(dim, keepdim)
