# BUG: assignment of a tensor is dst.copy_(src) with no steps of its own, so `x[:] = x[0]` is refused as a partial overlap and a value with a leading axis of size 1 does not fit the view, where PyTorch drops such axes and expands the value before it copies.
def _copy_to(dst, src):
    return dst.copy_(src)
