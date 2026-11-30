# BUG: _checked_index accepts indices in [-size, 0) with wrap=True and returns them as they are, so the positions computed from them point before the element they mean.
# ruff: noqa: F821
def _checked_index(index, size, dim, error, wrap=False):
    if index.dtype is not int64:
        raise error("an index tensor must have dtype int64")
    if index.numel() == 0:
        return index
    low, high = index.amin().item(), index.amax().item()
    lowest = -size if wrap else 0
    if low < lowest or high >= size:
        bad = low if low < lowest else high
        raise error(f"index {bad} is out of bounds for dimension {dim} with size {size}")
    return index
