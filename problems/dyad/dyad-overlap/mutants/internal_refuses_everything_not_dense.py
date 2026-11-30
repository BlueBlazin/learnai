# BUG: "too hard" is treated as "yes": every tensor that is not dense is refused, so a stepped slice or a column cannot be written in place.
# ruff: noqa: F821
def _check_no_internal_overlap(t):
    if not _is_non_overlapping_and_dense(t):
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor refers to a "
            "single memory location. Please clone() the tensor before performing the operation."
        )
