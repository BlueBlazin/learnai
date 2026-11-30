# BUG: the dense test walks the cells, in order of the strides, and checks that they count up from the offset; the answer is right, but the cost grows with the number of elements and a record of 10**12 elements does not finish.
# ruff: noqa: F821
def _is_non_overlapping_and_dense(t):
    axes = sorted(range(t.ndim), key=lambda d: -t._strides[d])
    shape = tuple(t.shape[d] for d in axes)
    strides = tuple(t._strides[d] for d in axes)
    expected = t._offset
    for position in strided_positions(View(None, t._offset, shape, strides)):
        if position != expected:
            return False
        expected += 1
    return True
