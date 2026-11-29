# BUG: `x[0] = 1.0` on a matrix writes the first cell of the view `x[0]`; this lesson writes only through a 0-d view.
# ruff: noqa: F821
class Tensor:
    def __setitem__(self, index, value):
        index = index if isinstance(index, tuple) else (index,)
        if _has_tensor_index(index):
            raise NotImplementedError  # dyad-index-tensors
        if isinstance(value, Tensor):
            raise NotImplementedError  # dyad-inplace
        target = self[index]
        storage = self._storage
        storage.device.write(storage.buffer, target._offset, value)
        storage._version += 1
