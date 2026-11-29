# BUG: writing one element stores the value but does not raise the storage's `_version`.
# ruff: noqa: F821
class Tensor:
    def __setitem__(self, index, value):
        index = index if isinstance(index, tuple) else (index,)
        if _has_tensor_index(index):
            raise NotImplementedError  # dyad-index-tensors
        target = self[index]
        if isinstance(value, Tensor):
            raise NotImplementedError  # dyad-inplace
        if target.ndim > 0:
            raise NotImplementedError  # dyad-inplace
        storage = self._storage
        storage.device.write(storage.buffer, target._offset, value)
