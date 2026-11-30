# BUG: any stride of 0 is refused, also on an axis of size 1, where the stride is never used and no two elements share a cell.
def _check_no_internal_overlap(t):
    if 0 in t._strides:
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor refers to a "
            "single memory location. Please clone() the tensor before performing the operation."
        )
