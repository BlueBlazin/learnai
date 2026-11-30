# BUG: `x[0] = 1.0` on a matrix writes the first cell of the view `x[0]`; this lesson writes only through a 0-d view.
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
        storage = self._storage
        storage.device.write(storage.buffer, target._offset, value)
        storage._version += 1
