# BUG: whether the index tensors are adjacent is judged on the items of the index as written, so an integer between two index tensors counts as a separator and the index axes are moved to the front; PyTorch applies the integer first, its axis is gone, and the tensors on both sides of it are adjacent.
# ruff: noqa: F821
class Tensor:
    def _getitem_tensors(self, index):
        device = self._storage.device
        source, indices = _split_index(self, index)
        positions = _index_positions(source, indices)
        marks = [n for n, item in enumerate(index) if isinstance(item, Tensor) and item.ndim > 0]
        between = index[marks[0] : marks[-1] + 1]
        indexed = [d for d, ix in enumerate(indices) if ix is not None]
        adjacent = indexed[-1] - indexed[0] + 1 == len(indexed)
        if adjacent and indexed[0] > 0 and any(isinstance(item, int) for item in between):
            k = positions.ndim - (source.ndim - len(indexed))
            first = indexed[0]
            order = list(range(first, first + k)) + list(range(first)) + list(range(first + k, positions.ndim))
            positions = positions.permute(*order).contiguous()
        out = zeros(positions.shape, dtype=self.dtype, device=device)
        device.take(out._operand(), self._storage.buffer, positions._operand())
        return out
