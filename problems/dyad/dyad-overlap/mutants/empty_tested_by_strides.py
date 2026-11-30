# BUG: a tensor with no elements is tested by its strides like any other, so an empty record with odd strides counts as not dense, and one with a stride of 0 beside an axis of two or more is refused, where PyTorch calls every empty tensor dense.
def _is_non_overlapping_and_dense(t):
    expected = 1
    for stride, size in sorted((s, n) for n, s in zip(t.shape, t._strides) if n >= 2):
        if stride != expected:
            return False
        expected *= size
    return True


def _check_no_internal_overlap(t):
    if any(stride == 0 and size > 1 for size, stride in zip(t.shape, t._strides)):
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor refers to a "
            "single memory location. Please clone() the tensor before performing the operation."
        )
