# BUG: a None between two index tensors is not counted as a separator: the index axes stay where the first indexed axis was and the new axis follows them, where PyTorch, for which the new axis lies between the two, moves the index axes to the front.
# ruff: noqa: F821
class Tensor:
    def _getitem_tensors(self, index):
        device = self._storage.device
        source, indices = _split_index(self, index)
        made = []  # the axes of source that a None made
        axis, named = 0, sum(1 for item in index if item is not None and item is not Ellipsis)
        named += sum(item.ndim - 1 for item in index if isinstance(item, Tensor) and item.dtype is bool)
        for item in index:
            if item is Ellipsis:
                axis += self.ndim - named
            elif item is None:
                made.append(axis)
                axis += 1
            elif isinstance(item, Tensor) and item.dtype is bool:
                axis += item.ndim
            elif not isinstance(item, int) and not (isinstance(item, Tensor) and item.ndim == 0):
                axis += 1
        indexed = [d for d, ix in enumerate(indices) if ix is not None]
        inside = [d for d in made if indexed[0] < d < indexed[-1]]
        gaps = [d for d in range(indexed[0], indexed[-1] + 1) if indices[d] is None]
        if inside and gaps == inside:
            for d in reversed(inside):
                source = source.squeeze(d)
                del indices[d]
            positions = _index_positions(source, indices)
            block = positions.ndim - (source.ndim - len(indexed))
            for _ in inside:
                positions = positions.unsqueeze(indexed[0] + block)
        else:
            positions = _index_positions(source, indices)
        out = zeros(positions.shape, dtype=self.dtype, device=device)
        device.take(out._operand(), self._storage.buffer, positions._operand())
        return out
