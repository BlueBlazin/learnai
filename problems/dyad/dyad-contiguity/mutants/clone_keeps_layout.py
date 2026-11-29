# BUG: clone copies the whole storage cell for cell and keeps the offset and strides, so the result is not contiguous and holds cells it does not cover.
# ruff: noqa: F821
class Tensor:
    def clone(self):
        size = self._storage.size
        storage = Storage(self._storage.device, self.dtype, size=size)
        self._storage.device.copy(
            View(storage.buffer, 0, (size,), (1,)), View(self._storage.buffer, 0, (size,), (1,))
        )
        return Tensor(storage, self.shape, self._strides, self._offset)
