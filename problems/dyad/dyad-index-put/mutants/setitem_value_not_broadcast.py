# BUG: a tensor value must have exactly the shape of x[index], so a row assigned to several rows is refused where PyTorch expands it.
# ruff: noqa: F821
class Tensor:
    def _setitem_tensors(self, index, value):
        device = self._storage.device
        source, indices = _split_index(self, index)
        positions = _index_positions(source, indices)
        if not isinstance(value, Tensor):
            value = tensor(value, dtype=self.dtype, device=device)
        elif value.dtype is not self.dtype:
            raise RuntimeError("Index put requires the source and destination dtypes match")
        if value.ndim > 0 and value.shape != positions.shape:
            raise RuntimeError("shape mismatch: value tensor must have the shape of the indexing result")
        value = value.expand(positions.shape)
        _common_device(self, value).put(
            self._storage.buffer, positions._operand(), value._operand()
        )
        self._storage._version += 1
