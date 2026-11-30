# BUG: axes of size 1 are not left out, so x[:1] with strides (4, 1) is not dense: the stride of an axis of size 1 is never used and must not count.
def _is_non_overlapping_and_dense(t):
    if 0 in t.shape:
        return True
    expected = 1
    for stride, size in sorted((s, n) for n, s in zip(t.shape, t._strides) if n >= 1):
        if stride != expected:
            return False
        expected *= size
    return True
