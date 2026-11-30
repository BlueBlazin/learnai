# BUG: an index tensor with one element is treated as a slice of length 1, so the result is a view that shares the storage of x, where indexing with a tensor always copies.
# ruff: noqa: F821
class Tensor:
    def _getitem_tensors(self, index):
        device = self._storage.device
        source, indices = _split_index(self, index)
        if len(index) == 1 and isinstance(index[0], Tensor) and index[0].dtype is int64 and index[0].shape == (1,):
            i = _checked_index(index[0], self.shape[0], 0, IndexError, wrap=True).item()
            return self[i : i + 1]
        positions = _index_positions(source, indices)
        out = zeros(positions.shape, dtype=self.dtype, device=device)
        device.take(out._operand(), self._storage.buffer, positions._operand())
        return out
