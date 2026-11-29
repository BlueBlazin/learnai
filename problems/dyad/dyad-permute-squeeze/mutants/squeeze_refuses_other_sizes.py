# BUG: squeeze(dim) raises when the named axis does not have size 1; PyTorch returns the tensor unchanged.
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
        if dim is not None and any(self.shape[d] != 1 for d in chosen):
            raise RuntimeError("cannot squeeze an axis whose size is not 1")
        keep = [d for d in range(self.ndim) if d not in chosen or self.shape[d] != 1]
        return self._make_view(
            [self.shape[d] for d in keep], [self._strides[d] for d in keep], self._offset
        )
