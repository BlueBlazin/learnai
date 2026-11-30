# BUG: internal overlap is detected by comparing the number of elements with the size of the storage, which misses an expanded view of a larger storage (x[0].expand(2, 4) over twelve cells).
def _check_no_internal_overlap(t):
    if t.numel() > t._storage.size:
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor refers to a "
            "single memory location. Please clone() the tensor before performing the operation."
        )
