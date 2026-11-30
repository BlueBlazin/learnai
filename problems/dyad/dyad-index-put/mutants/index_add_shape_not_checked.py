# BUG: index_add_ does not compare the shape of source with that of x off dim, so a source with fewer columns is added to the leading columns where PyTorch raises.
# ruff: noqa: F821
class Tensor:
    def index_add_(self, dim, index, source):
        device = _common_device(self, index, source)
        dim = _normalize_dim(dim, self.ndim)
        if index.ndim != 1 or index.shape[0] != source.shape[dim]:
            raise RuntimeError("index_add_(): Number of indices should be equal to source.size(dim)")
        if source.dtype is not self.dtype:
            raise RuntimeError("index_add_(): self and source must have the same scalar type")
        if source.ndim != self.ndim:
            raise RuntimeError("source tensor shape must match self tensor shape, excluding the specified dimension")
        along = [1] * self.ndim
        along[dim] = index.shape[0]
        index = index.reshape(along).expand(source.shape)
        positions = _positions_along(self, dim, index, "source")
        _check_no_internal_overlap(self)
        device.put_add(self._storage.buffer, positions._operand(), source._operand())
        self._storage._version += 1
        return self
