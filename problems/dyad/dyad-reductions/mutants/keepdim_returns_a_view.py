# BUG: with keepdim the result is computed without the reduced axes and returned as a view of that tensor with the axes put back, so the result does not own its storage (`_base` is set), where PyTorch returns a tensor of its own.
# ruff: noqa: F821
def _reduce(op, t, dim, keepdim, initial=None):
    dims = _reduction_dims(dim, t.ndim)
    device = t._storage.device
    if initial is None:
        if any(t.shape[d] == 0 for d in dims):
            if dim is None or dim == ():
                raise RuntimeError("Expected reduction dim to be specified for input.numel() == 0.")
            raise IndexError("Expected reduction dim to have non-zero size.")
        out = t[tuple(0 if d in dims else slice(None) for d in range(t.ndim))].clone()
    else:
        shape = [n for d, n in enumerate(t.shape) if d not in dims]
        out = full(shape, initial, dtype=t.dtype, device=device)
    dst = out
    for d in dims:
        dst = dst.unsqueeze(d)
    device.reduce(op, dst.expand(t.shape)._operand(), t._operand())
    return dst if keepdim else out
