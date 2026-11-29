# BUG: squeeze(dim) removes the named axis whatever its size, so the result covers only index 0 of an axis that had more.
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
        if dim is None:
            keep = [d for d in range(self.ndim) if self.shape[d] != 1]
        else:
            keep = [d for d in range(self.ndim) if d not in chosen]
        return self._make_view(
            [self.shape[d] for d in keep], [self._strides[d] for d in keep], self._offset
        )
