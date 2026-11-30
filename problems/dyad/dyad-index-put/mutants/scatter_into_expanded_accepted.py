# BUG: scatter_ and scatter_add_ do not check the output for internal overlap, so a tensor with a stretched axis is written where PyTorch raises.
# ruff: noqa: F821
def _scatter(kernel, t, dim, index, src):
    device = _common_device(t, index)
    dim = _normalize_dim(dim, t.ndim)
    if not isinstance(src, Tensor):
        src = tensor(src, dtype=t.dtype, device=device).expand(index.shape)
    elif src.dtype is not t.dtype:
        raise RuntimeError("scatter(): Expected self.dtype to be equal to src.dtype")
    if src.ndim != index.ndim or any(i > s for i, s in zip(index.shape, src.shape)):
        raise RuntimeError("Expected index to be no larger than src")
    positions = _positions_along(t, dim, index, "index")
    src = src[tuple(slice(0, n) for n in index.shape)]
    getattr(_common_device(t, src), kernel)(t._storage.buffer, positions._operand(), src._operand())
    t._storage._version += 1
    return t
