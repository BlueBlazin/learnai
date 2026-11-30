# BUG: index_add_ reads slices, adds source, and writes back with put instead of put_add, so repeated indices accumulate only one slice.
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
        expanded = index.reshape(along).expand(source.shape)
        ends = target.ndim > 1 and dim in (0, target.ndim - 1)
        positions = _positions_along(
            target, dim, expanded, "source", RuntimeError if ends else IndexError
        )
        taken = zeros(source.shape, dtype=self.dtype, device=device)
        device.take(taken._operand(), self._storage.buffer, positions._operand())
        updated = (taken | source) if self.dtype is bool else (taken + source)
        device.put(self._storage.buffer, positions._operand(), updated._operand())
        self._storage._version += 1
        return self
