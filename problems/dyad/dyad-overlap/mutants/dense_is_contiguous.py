# BUG: dense is taken to mean contiguous: the axes are tested from the right and not in order of their strides, so a permuted tensor such as x.mT is not dense and x.add_(x.mT) is let through as too hard.
def _is_non_overlapping_and_dense(t):
    if 0 in t.shape:
        return True
    expected = 1
    for size, stride in zip(reversed(t.shape), reversed(t._strides)):
        if size < 2:
            continue
        if stride != expected:
            return False
        expected *= size
    return True
