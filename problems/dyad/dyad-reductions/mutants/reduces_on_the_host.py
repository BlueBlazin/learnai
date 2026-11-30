# BUG: a reduction over every axis is computed on the host: the elements are read one by one with tolist() and folded in Python, so no reduce kernel runs and the device is asked for every element.
# ruff: noqa: F821
import itertools


def _reduce(op, t, dim, keepdim, initial=None):
    if keepdim is _NO_DIM:
        keepdim = False
    elif dim is _NO_DIM:
        raise TypeError("keepdim needs dim: pass dim=None to reduce every axis")
    dims = _reduction_dims(dim, t.ndim)
    device = t._storage.device
    if initial is not None and len(dims) == t.ndim and t.ndim > 0:
        value = initial
        f = BINARY_FUNCTIONS[op]
        for index in itertools.product(*map(range, t.shape)):
            value = f(value, t[index].item())
        return full([1] * t.ndim if keepdim else [], value, dtype=t.dtype, device=device)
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
    dst = out
    if not keepdim:
        for d in dims:
            dst = dst.unsqueeze(d)
    device.reduce(op, dst.expand(t.shape)._operand(), t._operand())
    return out
