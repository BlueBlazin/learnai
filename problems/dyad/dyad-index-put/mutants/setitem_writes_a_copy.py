# BUG: x[index] = value writes into the tensor that x[index] returns, which is a copy, so x does not change.
# ruff: noqa: F821
class Tensor:
    def _setitem_tensors(self, index, value):
        if isinstance(value, Tensor):
            while value.ndim > 0 and value.shape[0] == 1:
                value = value[0]
        else:
            _check_number(value, self.dtype, unpack=True)
            value = tensor(value, dtype=self.dtype, device=self._storage.device)
        target = self[index]
        if value.dtype is not self.dtype:
            raise RuntimeError("Index put requires the source and destination dtypes match")
        _check_no_overlap(self, value)
        try:
            value = value.expand(target.shape)
        except RuntimeError:
            raise RuntimeError("shape mismatch: value tensor cannot be broadcast to indexing result") from None
        if target.numel() > 0:
            target.copy_(value)
        self._storage._version += 1
