# BUG: a stride may be larger than the previous stride times the previous size, so a view with gaps (x[::2], x[:, 1:3]) counts as dense although it does not fill its block.
def _is_non_overlapping_and_dense(t):
    if 0 in t.shape:
        return True
    expected = 1
    for stride, size in sorted((s, n) for n, s in zip(t.shape, t._strides) if n >= 2):
        if stride < expected:
            return False
        expected = stride * size
    return True
