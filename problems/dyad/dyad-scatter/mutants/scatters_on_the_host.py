# BUG: _scatter writes each cell individually via device.read and device.write on the host instead of making one put or put_add kernel call.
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
        src = src[tuple(slice(0, n) for n in index.shape)]
        for cell, item in zip(positions.reshape(-1).tolist(), src.reshape(-1).tolist()):
            if kernel == "put_add":
                old = device.read(t._storage.buffer, cell)
                item = (old or item) if t.dtype is bool else old + item
                item = _wrap_int64(item) if t.dtype is int64 else item
            device.write(t._storage.buffer, cell, item)
    t._storage._version += 1
    return t
