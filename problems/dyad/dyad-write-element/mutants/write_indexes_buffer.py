# BUG: the value is assigned into the buffer directly instead of through device.write, so nothing casts it (a float is refused by an int64 array) and the write fails on a device whose buffers cannot be indexed.
# ruff: noqa: F821
class Tensor:
    def __setitem__(self, index, value):
        index = index if isinstance(index, tuple) else (index,)
        if _has_tensor_index(index):
            raise NotImplementedError  # dyad-index-put
        target = self[index]
        if isinstance(value, Tensor):
            raise NotImplementedError  # dyad-inplace
        if target.ndim > 0:
            raise NotImplementedError  # dyad-inplace
        storage = self._storage
        storage.buffer[target._offset] = value
        storage._version += 1
