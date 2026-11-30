# BUG: a tensor value of another dtype is cast to the dtype of x and written, where PyTorch raises RuntimeError.
# ruff: noqa: F821
class Tensor:
    def _setitem_tensors(self, index, value):
        device = self._storage.device
        source, indices = _split_index(self, index)
        positions = _index_positions(source, indices)
        if not isinstance(value, Tensor):
            value = tensor(value, dtype=self.dtype, device=device)
        elif value.dtype is not self.dtype:
            value = value.to(self.dtype)
        try:
            value = value.expand(positions.shape)
        except RuntimeError:
            raise RuntimeError("shape mismatch: value tensor cannot be broadcast to indexing result") from None
        _common_device(self, value).put(
            self._storage.buffer, positions._operand(), value._operand()
        )
        self._storage._version += 1
