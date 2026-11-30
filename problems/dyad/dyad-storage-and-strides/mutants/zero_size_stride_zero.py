# BUG: the contiguous strides multiply by a size of 0 as it is, so every stride to the left of an empty axis is 0; PyTorch counts a size of 0 as 1.
def _contiguous_strides(shape):
    strides = [1] * len(shape)
    for d in range(len(shape) - 2, -1, -1):
        strides[d] = strides[d + 1] * shape[d + 1]
    return tuple(strides)
