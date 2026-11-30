# BUG: every list becomes an int64 tensor, a list of bools too, so x[[True, False, True]] picks rows 1, 0, 1 where PyTorch reads a mask and picks rows 0 and 2.
# ruff: noqa: F821
def _list_index(item, device):
    return tensor(item, dtype=int64, device=device)
