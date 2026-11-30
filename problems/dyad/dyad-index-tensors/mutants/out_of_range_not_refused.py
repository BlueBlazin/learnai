# BUG: index tensors are not checked against the size of their axis: an index one past the end reads the next cell of the storage (the neighboring row) where PyTorch raises IndexError.
# ruff: noqa: F821
def _split_index(t, index):
    device = t._storage.device
    basic, pending = [], []
    for item in index:
        if isinstance(item, (list, tuple)):
            item = tensor(item, dtype=None if item else int64, device=device)
        elif isinstance(item, Tensor) and item.ndim == 0 and item.dtype is int64:
            item = item.item()
        if not isinstance(item, Tensor):
            basic.append(item)
            pending.append(None)
        elif item.dtype is bool:
            if item.ndim == 0:
                raise IndexError("dyad does not support a 0-d bool mask as an index")
            found = item.nonzero()
            for k in range(item.ndim):
                basic.append(slice(None))
                pending.append((found[:, k], item.shape[k]))
        elif item.dtype is int64:
            basic.append(slice(None))
            pending.append((item, None))
        else:
            raise IndexError("tensors used as indices must be long, int, byte or bool tensors")
    source = t[tuple(basic)]
    specified = sum(1 for item in basic if item is not None and item is not Ellipsis)
    indices = [None] * source.ndim
    axis, expanded = 0, False
    for item, entry in zip(basic, pending):
        if item is Ellipsis:
            axis += 0 if expanded else t.ndim - specified
            expanded = True
        elif item is None or isinstance(item, slice):
            if entry is not None:
                ix, mask_size = entry
                _common_device(t, ix)
                size = source.shape[axis]
                if mask_size is None:
                    ix = where(ix < 0, ix + size, ix)
                elif mask_size != size:
                    raise IndexError("The shape of the mask does not match the shape of the indexed tensor")
                indices[axis] = ix
            axis += 1
    return source, indices
