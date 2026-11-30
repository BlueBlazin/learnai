# BUG: each tensor counts its own writes, so a write through a view leaves the `_version` of the base and of every other view at its old value; the count belongs to the storage.
# ruff: noqa: F821
class Tensor:
    @property
    def _version(self):
        return getattr(self, "_writes", 0)

    def __setitem__(self, index, value):
        index = _index_tuple(index)
        if _has_tensor_index(index):
            raise NotImplementedError  # dyad-index-put
        target = self[index]
        if isinstance(value, Tensor):
            raise NotImplementedError  # dyad-inplace
        _check_number(value, self.dtype, unpack=True)
        if target.ndim > 0:
            raise NotImplementedError  # dyad-inplace
        storage = self._storage
        storage.device.write(storage.buffer, target._offset, value)
        self._writes = getattr(self, "_writes", 0) + 1
