# BUG: assignment expands the value to the view without first dropping its leading axes of size 1, so `x[0] = y` with y of shape (1, 4) raises where PyTorch writes the row.
def _copy_to(dst, src):
    if src.shape == dst.shape:
        return dst.copy_(src)
    if src.ndim == 0:
        return dst.fill_(src)
    return dst.copy_(src.expand(dst.shape))
