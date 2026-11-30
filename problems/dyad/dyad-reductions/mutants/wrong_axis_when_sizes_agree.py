# BUG: the result is expanded to the shape of the tensor as it is whenever broadcasting allows, without first putting the reduced axes back in their places, so on a tensor with two axes of one size sum(dim=1) sums over axis 0.
# ruff: noqa: F821
def _reduce(op, t, dim, keepdim, initial=None):
    if keepdim is _NO_DIM:
        keepdim = False
    elif dim is _NO_DIM:
        raise TypeError("keepdim needs dim: pass dim=None to reduce every axis")
    dims = _reduction_dims(dim, t.ndim)
    device = t._storage.device
    if initial is None:
        if any(t.shape[d] == 0 for d in dims):
            if dim is None or (isinstance(dim, (tuple, list)) and not dim):
                raise RuntimeError(
                    "Expected reduction dim to be specified for input.numel() == 0. "
                    "Specify the reduction dim with the 'dim' argument."
                )
            raise IndexError("Expected reduction dim to have non-zero size.")
        first = slice(0, 1) if keepdim else 0
        out = t[tuple(first if d in dims else slice(None) for d in range(t.ndim))].clone()
    else:
        shape = [1 if d in dims else n for d, n in enumerate(t.shape) if keepdim or d not in dims]
        out = full(shape, initial, dtype=t.dtype, device=device)
    try:
        dst = out.expand(t.shape)
    except RuntimeError:
        dst = out
        for d in dims:
            dst = dst.unsqueeze(d)
        dst = dst.expand(t.shape)
    device.reduce(op, dst._operand(), t._operand())
    return out
