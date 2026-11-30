# BUG: index_add_ expands a source of size 1 on an off-dim axis to match self instead of rejecting it via _check_index_add, where PyTorch raises RuntimeError.
# ruff: noqa: F821
class Tensor:
    def index_add_(self, dim, index, source):
        _check_tensor(index, "index_add_(): argument 'index'")
        _check_tensor(source, "index_add_(): argument 'source'")
        dim = _normalize_dim(dim, self.ndim)
        if index.ndim > 1:
            raise IndexError("index_add_(): Index is supposed to be a vector")
        if index.dtype is not int64:
            raise RuntimeError("index_add_(): Expected dtype int64 for index")
        if source.dtype is not self.dtype:
            raise RuntimeError("index_add_(): self and source must have the same scalar type")
        if self.ndim > 0 and source.ndim == self.ndim and source.shape[dim] == index.numel():
            expected = list(self.shape)
            expected[dim] = index.numel()
            if all(s in (1, e) for s, e in zip(source.shape, expected)):
                source = source.expand(expected)
        dim = _check_index_add(self, dim, index, source)
        device = _common_device(self, index, source)
        _check_no_internal_overlap(self)
        _check_no_overlap(self, index, source)
        target = self.reshape(1) if self.ndim == 0 else self
        source = source.reshape(1) if source.ndim == 0 else source
        along = [1] * target.ndim
        along[dim] = index.numel()
        index = index.reshape(along).expand(source.shape)
        ends = target.ndim > 1 and dim in (0, target.ndim - 1)
        positions = _positions_along(
            target, dim, index, "source", RuntimeError if ends else IndexError
        )
        device.put_add(self._storage.buffer, positions._operand(), source._operand())
        self._storage._version += 1
        return self
