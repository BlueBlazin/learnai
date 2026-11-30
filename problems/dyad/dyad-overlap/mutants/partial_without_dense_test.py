# BUG: the ranges are compared without asking whether both tensors are dense, so the interleaved views v[::2] and v[1::2], whose "blocks" are not their cells, are refused.
def _check_no_partial_overlap(dst, src):
    if dst._storage is not src._storage or dst.numel() == 0 or src.numel() == 0:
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
