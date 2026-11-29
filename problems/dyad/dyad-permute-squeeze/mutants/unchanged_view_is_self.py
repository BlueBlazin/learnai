# BUG: transpose(d, d) and a squeeze that removes nothing return `self`; PyTorch returns a new view.
# ruff: noqa: F821
class Tensor:
    def transpose(self, dim0, dim1):
        dim0, dim1 = _normalize_dim(dim0, self.ndim), _normalize_dim(dim1, self.ndim)
        if dim0 == dim1:
            return self
        dims = list(range(self.ndim))
        dims[dim0], dims[dim1] = dims[dim1], dims[dim0]
        return self.permute(dims)

    def squeeze(self, dim=None):
        if dim is None:
            chosen = range(self.ndim)
        else:
            dims = dim if isinstance(dim, (tuple, list)) else (dim,)
            chosen = [_normalize_dim(d, self.ndim) for d in dims]
            if len(set(chosen)) != len(chosen):
                raise RuntimeError("dim appears multiple times in the list of dims")
        keep = [d for d in range(self.ndim) if d not in chosen or self.shape[d] != 1]
        if len(keep) == self.ndim:
            return self
        return self._make_view(
            [self.shape[d] for d in keep], [self._strides[d] for d in keep], self._offset
        )
