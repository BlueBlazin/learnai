# BUG: transpose swaps the two sizes but leaves the strides where they were, which reinterprets the cells in row-major order instead of swapping the axes.
# ruff: noqa: F821
class Tensor:
    def transpose(self, dim0, dim1):
        dims = list(range(self.ndim))
        dim0, dim1 = _normalize_dim(dim0, self.ndim), _normalize_dim(dim1, self.ndim)
        if self.ndim > 0:
            dims[dim0], dims[dim1] = dim1, dim0
        shape = [self.shape[d] for d in dims]
        return self._make_view(shape, self._strides, self._offset)
