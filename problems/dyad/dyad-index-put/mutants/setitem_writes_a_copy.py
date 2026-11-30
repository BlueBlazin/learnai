# BUG: x[index] = value writes into the tensor that x[index] returns, which is a copy, so x does not change.
class Tensor:
    def _setitem_tensors(self, index, value):
        target = self[index]
        if isinstance(value, Tensor):
            if value.dtype is not self.dtype:
                raise RuntimeError("Index put requires the source and destination dtypes match")
            try:
                value = value.expand(target.shape)
            except RuntimeError:
                raise RuntimeError("shape mismatch: value tensor cannot be broadcast to indexing result") from None
            if target.ndim == 0:
                target.fill_(value)
            else:
                target.copy_(value)
        else:
            target.fill_(value)
        self._storage._version += 1
