# BUG: the position is computed from the index and the strides alone, without the offset of the tensor written through, so a write through a view lands in the wrong cell; through a tensor at offset 0 it is right.
# ruff: noqa: F821
class Tensor:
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
        storage.device.write(storage.buffer, target._offset - self._offset, value)
        storage._version += 1
