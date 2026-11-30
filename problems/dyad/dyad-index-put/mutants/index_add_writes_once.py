# BUG: index_add_ reads the slices, adds, and writes them back with a plain write, so a slice that the index names several times takes one of its source slices and not all of them.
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
        positions = _positions_along(self, dim, index, "source")
        _check_no_internal_overlap(self)
        current = zeros(positions.shape, dtype=self.dtype, device=device)
        device.take(current._operand(), self._storage.buffer, positions._operand())
        device.put(self._storage.buffer, positions._operand(), (current + source)._operand())
        self._storage._version += 1
        return self
