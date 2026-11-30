# BUG: cat copies each input's cells in storage order from its offset and ignores its strides, so a transposed, stepped, or expanded input arrives with its elements in the wrong places.
# ruff: noqa: F821
def cat(tensors, dim=0):
    tensors = list(tensors)
    if not tensors:
        raise ValueError("cat(): expected a non-empty list of Tensors")
    for position, t in enumerate(tensors):
        if t.ndim == 0:
            raise RuntimeError(f"zero-dimensional tensor (at position {position}) cannot be concatenated")
    device = _common_device(*tensors)
    dtype = result_type(*tensors)
    parts = [t for t in tensors if t.shape != (0,)] or tensors[:1]
    first = parts[0]
    dim = _normalize_dim(dim, first.ndim)
    for t in parts:
        if t.ndim != first.ndim:
            raise RuntimeError("Tensors must have same number of dimensions")
        for d in range(first.ndim):
            if d != dim and t.shape[d] != first.shape[d]:
                raise RuntimeError("Sizes of tensors must match except in the joined dimension")
    shape = list(first.shape)
    shape[dim] = sum(t.shape[dim] for t in parts)
    out = zeros(shape, dtype=dtype, device=device)
    start = 0
    for t in parts:
        stop = start + t.shape[dim]
        piece = out[(slice(None),) * dim + (slice(start, stop),)]
        device.copy(piece._operand(), View(t._storage.buffer, t._offset, t.shape, _contiguous_strides(t.shape)))
        start = stop
    return out
