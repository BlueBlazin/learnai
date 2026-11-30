# BUG: index_add_ always passes RuntimeError to _positions_along, so out-of-range indices on 1-D tensors or middle axes raise RuntimeError where PyTorch raises IndexError.
# ruff: noqa: F821
class Tensor:
    def index_add_(self, dim, index, source):
        dim = _check_index_add(self, dim, index, source)
        device = _common_device(self, index, source)
        _check_no_internal_overlap(self)
        _check_no_overlap(self, index, source)
        target = self.reshape(1) if self.ndim == 0 else self
        source = source.reshape(1) if source.ndim == 0 else source
        along = [1] * target.ndim
        along[dim] = index.numel()
        index = index.reshape(along).expand(source.shape)
        positions = _positions_along(target, dim, index, "source", RuntimeError)
        device.put_add(self._storage.buffer, positions._operand(), source._operand())
        self._storage._version += 1
        return self
