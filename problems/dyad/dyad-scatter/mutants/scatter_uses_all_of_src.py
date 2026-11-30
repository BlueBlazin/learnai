# BUG: _scatter does not slice src to the corner matching index.shape, so a larger src sends elements from the wrong coordinates.
# ruff: noqa: F821
def _scatter(kernel, t, dim, index, src):
    _check_tensor(index, "scatter(): argument 'index'")
    tensors = [t, index]
    if isinstance(src, Tensor):
        tensors.append(src)
    elif kernel == "put_add":
        raise TypeError(f"scatter_add_(): argument 'src' must be Tensor, not {type(src).__name__}")
    else:
        _check_number(src, t.dtype)
    device = _common_device(*tensors)
    dim = _normalize_dim(dim, t.ndim)
    if isinstance(src, Tensor) and src.dtype is not t.dtype:
        raise RuntimeError("scatter(): Expected self.dtype to be equal to src.dtype")
    _check_no_internal_overlap(t)
    _check_no_overlap(t, *tensors[1:])
    if index.numel() > 0:
        index = index.reshape(1) if index.ndim == 0 else index
        if not isinstance(src, Tensor):
            src = tensor(src, dtype=t.dtype, device=device).expand(index.shape)
        _check_scatter_shapes(t, dim, index, src)
        positions = _positions_along(t, dim, index, "index")
        src = src.reshape(1) if src.ndim == 0 else src
        flat = src.contiguous().reshape(-1)[: index.numel()].reshape(index.shape)
        getattr(device, kernel)(t._storage.buffer, positions._operand(), flat._operand())
    t._storage._version += 1
    return t
