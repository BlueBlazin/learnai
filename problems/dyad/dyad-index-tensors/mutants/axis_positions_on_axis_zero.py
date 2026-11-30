# BUG: _axis_positions always puts the axis first (shape (size, 1, ..., 1)) and ignores `axis`, so the positions of an axis taken whole run along the wrong result axis.
# ruff: noqa: F821
def _axis_positions(size, stride, axis, ndim, device):
    shape = [1] * ndim
    shape[0] = size
    return (arange(size, device=device) * stride).view(shape)
