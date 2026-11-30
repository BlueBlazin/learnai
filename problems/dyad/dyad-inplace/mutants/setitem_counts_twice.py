# BUG: __setitem__ raises the version itself after _copy_to or fill_ has already raised it, so one assignment to a slice counts as two writes.
# ruff: noqa: F821
class Tensor:
    def __setitem__(self, index, value):
        index = index if isinstance(index, tuple) else (index,)
        if _has_tensor_index(index):
            raise NotImplementedError  # dyad-index-put
        target = self[index]
        storage = self._storage
        if isinstance(value, Tensor):
            _copy_to(target, value)
        elif target.ndim > 0:
            target.fill_(value)
        else:
            storage.device.write(storage.buffer, target._offset, value)
        storage._version += 1
