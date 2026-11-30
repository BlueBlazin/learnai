# BUG: every item before a mask is counted as one axis of x, a None too, so in x[None, mask] the mask is laid over axis 1 where PyTorch lays it over axis 0.
# ruff: noqa: F821
def _expand_masks(t, index):
    device = t._storage.device
    items = []
    for item in index:
        if isinstance(item, (list, tuple)):
            item = _list_index(item, device)
        elif isinstance(item, builtins.bool):
            item = tensor(item, device=device)
        items.append(item)

    def is_mask(item):
        return isinstance(item, Tensor) and item.dtype is bool

    def covered(item):  # the number of axes of t that an item indexes
        if item is None or item is Ellipsis:
            return 0
        return item.ndim if is_mask(item) else 1

    result, axis, expanded = [], 0, False
    for position, item in enumerate(items):
        if item is Ellipsis and not expanded:
            # The first "..." covers what the items after it leave over.
            axis = t.ndim - sum(covered(later) for later in items[position:])
            expanded = True
        if not is_mask(item):
            result.append(item)
            axis += 0 if item is Ellipsis else 1
            continue
        _common_device(t, item)
        if axis < 0 or axis + item.ndim > t.ndim:
            raise IndexError(f"too many indices for tensor of dimension {t.ndim}")
        if item.ndim == 0:
            t = t.unsqueeze(axis)
            item = item.reshape(1)
        for k in range(item.ndim):
            if item.shape[k] != t.shape[axis + k]:
                raise IndexError(
                    f"The shape of the mask {list(item.shape)} at index {k} does not match "
                    f"the shape of the indexed tensor {list(t.shape)} at index {axis + k}"
                )
        found = item.nonzero()
        result.extend(found[:, k] for k in range(item.ndim))
        axis += item.ndim
    return t, tuple(result)
