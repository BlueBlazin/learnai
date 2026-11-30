# BUG: two tensors over the same block always pass, without comparing their strides, so x.add_(x.mT) is not refused.
# ruff: noqa: F821
def _check_no_partial_overlap(dst, src):
    if dst._storage is not src._storage or dst.numel() == 0 or src.numel() == 0:
        return
    if not (_is_non_overlapping_and_dense(dst) and _is_non_overlapping_and_dense(src)):
        return
    dst_end, src_end = dst._offset + dst.numel(), src._offset + src.numel()
    if dst._offset == src._offset and dst_end == src_end:
        return
    if dst._offset < src_end and src._offset < dst_end:
        raise RuntimeError(
            "unsupported operation: some elements of the input tensor and the written-to tensor "
            "refer to a single memory location. Please clone() the tensor before performing the "
            "operation."
        )
