# BUG: index_add_ checks the index only after the kernel has run with it unwrapped and unchecked, so a refused call has already written and raised the version.
# ruff: noqa: F821
class Tensor:
    def index_add_(self, dim, index, source):
        device = _common_device(self, index, source)
        dim = _normalize_dim(dim, self.ndim)
        if index.ndim != 1 or index.shape[0] != source.shape[dim]:
            raise RuntimeError("index_add_(): Number of indices should be equal to source.size(dim)")
        if source.dtype is not self.dtype:
            raise RuntimeError("index_add_(): self and source must have the same scalar type")
        expected = self.shape[:dim] + source.shape[dim : dim + 1] + self.shape[dim + 1 :]
        if source.shape != expected:
            raise RuntimeError("source tensor shape must match self tensor shape, excluding the specified dimension")
        along = [1] * self.ndim
        along[dim] = index.shape[0]
        index = index.reshape(along).expand(source.shape)
        _check_no_internal_overlap(self)
        size = self.shape[dim]
        inside = where((index >= 0) & (index < size), index, 0)
        positions = _positions_along(self, dim, inside, "source")
        kept = where((index >= 0) & (index < size), source, 0)
        device.put_add(self._storage.buffer, positions._operand(), kept.to(self.dtype)._operand())
        self._storage._version += 1
        _positions_along(self, dim, index, "source")
        return self
