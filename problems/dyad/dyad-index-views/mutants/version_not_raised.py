# BUG: writing one element stores the value but does not raise the storage's `_version`.
class Tensor:
    def __setitem__(self, index, value):
        index = index if isinstance(index, tuple) else (index,)
        target = self[index]
        storage = self._storage
        storage.device.write(storage.buffer, target._offset, value)
