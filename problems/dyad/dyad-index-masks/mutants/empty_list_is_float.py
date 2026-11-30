# BUG: an empty list becomes the float32 tensor that dd.tensor([]) gives, which is refused as an index, where PyTorch reads an int64 tensor with no elements and returns an empty result.
# ruff: noqa: F821
def _list_index(item, device):
    values = tensor(item, device=device)
    if values.dtype is bool or values.numel() == 0:
        return values
    return tensor(item, dtype=int64, device=device)
