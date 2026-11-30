# BUG: the selected elements are read one at a time on the host, with the device's read for every position, and uploaded as a new tensor: no take kernel runs.
# ruff: noqa: F821
class Tensor:
    def _getitem_tensors(self, index):
        device = self._storage.device
        source, indices = _split_index(self, index)
        positions = _index_positions(source, indices)
        flat = positions.reshape(-1).tolist()
        values = [device.read(self._storage.buffer, p) for p in flat]
        return Tensor(Storage(device, self.dtype, values=values), positions.shape)
