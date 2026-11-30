# BUG: the sizes of a mask are not compared with the axes it covers: a mask shorter than its axis silently selects from the first elements where PyTorch raises IndexError.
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
            axis += covered(item)
            continue
        _common_device(t, item)
        if axis < 0 or axis + item.ndim > t.ndim:
            raise IndexError(f"too many indices for tensor of dimension {t.ndim}")
        if item.ndim == 0:
            t = t.unsqueeze(axis)
            item = item.reshape(1)
        found = item.nonzero()
        result.extend(found[:, k] for k in range(item.ndim))
        axis += item.ndim
    return t, tuple(result)
