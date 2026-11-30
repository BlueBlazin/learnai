# BUG: __setitem__ raises the version itself after _copy_to or fill_ has already raised it, so one assignment to a slice counts as two writes.
# ruff: noqa: F821
class Tensor:
    def __setitem__(self, index, value):
        index = _index_tuple(index)
        if _has_tensor_index(index):
            raise NotImplementedError  # dyad-index-put
        target = self[index]
        if isinstance(value, Tensor):
            _copy_to(target, value)
            self._storage._version += 1
            return
        _check_number(value, self.dtype, unpack=True)
        if target.ndim > 0:
            target.fill_(value)
            self._storage._version += 1
            return
        storage = self._storage
        storage.device.write(storage.buffer, target._offset, value)
        storage._version += 1
