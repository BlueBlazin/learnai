# BUG: squeeze(dim) checks dim and then removes every axis of size 1, not only the named ones.
# ruff: noqa: F821
class Tensor:
    def squeeze(self, dim=None):
        if dim is None:
            chosen = range(self.ndim)
        else:
            dims = dim if isinstance(dim, (tuple, list)) else (dim,)
            chosen = [_normalize_dim(d, self.ndim) for d in dims]
            if len(set(chosen)) != len(chosen):
                raise RuntimeError("dim appears multiple times in the list of dims")
        keep = [d for d in range(self.ndim) if self.shape[d] != 1]
        return self._make_view(
            [self.shape[d] for d in keep], [self._strides[d] for d in keep], self._offset
        )
