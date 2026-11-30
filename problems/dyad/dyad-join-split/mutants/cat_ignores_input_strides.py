# BUG: cat copies each input's cells in storage order from its offset and ignores its strides, so a transposed, stepped, or expanded input arrives with its elements in the wrong places.
# ruff: noqa: F821
def cat(tensors, dim=0):
    _check_tensor_list(tensors, "cat(): argument 'tensors'")
    if not _is_int(dim):
        raise TypeError(f"cat(): argument 'dim' must be int, not {type(dim).__name__}")
    if not tensors:
        raise ValueError("cat(): expected a non-empty list of Tensors")
    for position, t in enumerate(tensors):
        if t.ndim == 0:
            raise RuntimeError(
                f"zero-dimensional tensor (at position {position}) cannot be concatenated"
            )
    device = _common_device(*tensors)
    dtype = result_type(*tensors)
    parts = [t for t in tensors if t.shape != (0,)]
    if not parts:
        return zeros(0, dtype=dtype, device=device)
    first = parts[0]
    dim = _normalize_dim(dim, first.ndim)
    for position, t in enumerate(parts):
        if t.ndim != first.ndim:
            raise RuntimeError(
                f"Tensors must have same number of dimensions: got {first.ndim} and {t.ndim}"
            )
        for d in range(first.ndim):
            if d != dim and t.shape[d] != first.shape[d]:
                raise RuntimeError(
                    f"Sizes of tensors must match except in dimension {dim}. Expected size "
                    f"{first.shape[d]} but got size {t.shape[d]} for tensor number {position} "
                    "in the list."
                )
    shape = list(first.shape)
    shape[dim] = sum(t.shape[dim] for t in parts)
    out = zeros(shape, dtype=dtype, device=device)
    start = 0
    for t in parts:
        stop = start + t.shape[dim]
        piece = out[(slice(None),) * dim + (slice(start, stop),)]
        flat = View(t._storage.buffer, t._offset, t.shape, _contiguous_strides(t.shape))
        device.copy(piece._operand(), flat)
        start = stop
    return out
