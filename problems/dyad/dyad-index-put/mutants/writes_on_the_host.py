# BUG: x[index] = value writes the cells one at a time from the host, where one put kernel call does the work on the device.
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
        try:
            value = value.expand(positions.shape)
        except RuntimeError:
            raise RuntimeError("shape mismatch: value tensor cannot be broadcast to indexing result") from None
        _common_device(self, value)
        cells = positions.reshape(-1).tolist()
        for cell, item in zip(cells, value.reshape(-1).tolist()):
            device.write(self._storage.buffer, cell, item)
        self._storage._version += 1
