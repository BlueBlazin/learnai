# BUG: a tensor with no elements is not let through first, so the empty slice v[2:2], whose offset lies inside v, is refused although it covers no cell.
# ruff: noqa: F821
def _check_no_partial_overlap(dst, src):
    if dst._storage is not src._storage:
        return
    if not (_is_non_overlapping_and_dense(dst) and _is_non_overlapping_and_dense(src)):
        return
    dst_end, src_end = dst._offset + dst.numel(), src._offset + src.numel()
    if dst._offset == src._offset and dst_end == src_end:
        partial = dst._strides != src._strides
    else:
        partial = dst._offset < src_end and src._offset < dst_end
    if partial:
        raise RuntimeError(
            "unsupported operation: some elements of the input tensor and the written-to tensor "
            "refer to a single memory location. Please clone() the tensor before performing the "
            "operation."
        )
