# BUG: for a 0-d tensor with a start value and nothing to cast, _reduce returns the tensor itself: the values are right, but the result shares its cell with the input, and a later in-place write to one changes the other.
# ruff: noqa: F821
def _reduce(op, t, dim, keepdim, initial=None):
    dims = _reduction_dims(dim, t.ndim)
    device = t._storage.device
    if t.ndim == 0:
        return t
    if initial is None:
        if any(t.shape[d] == 0 for d in dims):
            if dim is None or dim == ():
                raise RuntimeError("Expected reduction dim to be specified for input.numel() == 0.")
            raise IndexError("Expected reduction dim to have non-zero size.")
        first = slice(0, 1) if keepdim else 0
        out = t[tuple(first if d in dims else slice(None) for d in range(t.ndim))].clone()
    else:
        shape = [1 if d in dims else n for d, n in enumerate(t.shape) if keepdim or d not in dims]
        out = full(shape, initial, dtype=t.dtype, device=device)
    dst = out
    if not keepdim:
        for d in dims:
            dst = dst.unsqueeze(d)
    device.reduce(op, dst.expand(t.shape)._operand(), t._operand())
    return out
