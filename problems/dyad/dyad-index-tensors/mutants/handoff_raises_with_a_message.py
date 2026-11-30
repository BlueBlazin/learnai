# BUG: the hand-off line raises NotImplementedError with a message. The judge reads that as an answer (PyTorch raises it with a message for some operations), not as a path a later lesson writes, so `x[mask]` counts as a wrong error.
# ruff: noqa: F821
def _split_index(t, index):
    if any(_is_mask_or_list(item) for item in index):
        raise NotImplementedError("masks and lists as indices are not supported yet")
    basic, tensors = [], []  # tensors[i]: the index tensor that item i of basic stands for
    for item in index:
        if isinstance(item, Tensor) and item.ndim == 0 and item.dtype is int64:
            item = item.item()  # PyTorch treats a 0-d index tensor as an integer
        if isinstance(item, Tensor):
            if item.dtype is not int64:
                raise IndexError("tensors used as indices must be long, int, byte or bool tensors")
            _common_device(t, item)
            basic.append(slice(None))
            tensors.append(item)
        else:
            basic.append(item)
            tensors.append(None)
    source = t[tuple(basic)]
    # Find the axis of the view that each ":" placeholder became.
    specified = sum(1 for item in basic if item is not None and item is not Ellipsis)
    indices = [None] * source.ndim
    axis, expanded = 0, False
    for item, ix in zip(basic, tensors):
        if item is Ellipsis:
            axis += 0 if expanded else t.ndim - specified
            expanded = True
        elif item is None or isinstance(item, slice):
            if ix is not None:
                indices[axis] = _checked_index(ix, source.shape[axis], axis, IndexError, wrap=True)
            axis += 1
        # An integer consumed an axis of t and left none in the view.
    return source, indices
