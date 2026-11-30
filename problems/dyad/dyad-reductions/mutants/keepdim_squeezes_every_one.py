# BUG: without keepdim the result is computed with the reduced axes kept and then every axis of size 1 is squeezed, so an axis of size 1 that was not reduced disappears too.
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
        out = t[tuple(slice(0, 1) if d in dims else slice(None) for d in range(t.ndim))].clone()
    else:
        shape = [1 if d in dims else n for d, n in enumerate(t.shape)]
        out = full(shape, initial, dtype=t.dtype, device=device)
    device.reduce(op, out.expand(t.shape)._operand(), t._operand())
    if keepdim:
        return out
    return Tensor(out._storage, [n for n in out.shape if n != 1])
