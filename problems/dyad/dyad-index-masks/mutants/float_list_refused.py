# BUG: a list that holds a float is refused with IndexError, as a float tensor is, where PyTorch truncates the floats of a list: x[[1.7]] is x[[1]].
# ruff: noqa: F821
def _list_index(item, device):
    values = tensor(item, device=device)
    if values.dtype is bool:
        return values
    if values.dtype is not int64 and values.numel() > 0:
        raise IndexError("tensors used as indices must be long, int, byte or bool tensors")
    return tensor(item, dtype=int64, device=device)
