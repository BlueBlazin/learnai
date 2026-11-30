# BUG: _checked_index wraps negative indices whatever `wrap` says, so the call without wrap, which the lesson on gather makes, accepts -1 where PyTorch's gather refuses it.
# ruff: noqa: F821
def _checked_index(index, size, dim, error, wrap=False):
    if index.dtype is not int64:
        raise error("an index tensor must have dtype int64")
    if index.numel() == 0:
        return index
    low, high = index.amin().item(), index.amax().item()
    lowest = -size
    if low < lowest or high >= size:
        bad = low if low < lowest else high
        raise error(f"index {bad} is out of bounds for dimension {dim} with size {size}")
    return where(index < 0, index + size, index) if low < 0 else index
