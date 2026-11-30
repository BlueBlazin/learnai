# BUG: _reduce without a start value does not test for a reduced axis of size 0 and lets the indexing at 0 fail, so amax() of a tensor with no elements raises IndexError where PyTorch raises RuntimeError.
# ruff: noqa: F821
def _reduce(op, t, dim, keepdim, initial=None):
    dims = _reduction_dims(dim, t.ndim)
    device = t._storage.device
    if initial is None:
        first = slice(0, 1) if keepdim else 0
        if any(t.shape[d] == 0 for d in dims):
            first = 0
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
