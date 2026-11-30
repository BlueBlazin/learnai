# BUG: the constructor downloads the cells and the tensor reads that copy, so a cell that changes in the storage afterward is still read with its old value.
# ruff: noqa: F821
class Tensor:
    def __init__(self, storage, shape, strides=None, offset=0):
        self._storage = storage
        self.shape = tuple(shape)
        self._strides = _contiguous_strides(self.shape) if strides is None else tuple(strides)
        self._offset = offset
        self._base = None
        self._cells = storage.tolist()

    def item(self):
        if self.numel() != 1:
            raise RuntimeError(
                f"a Tensor with {self.numel()} elements cannot be converted to Scalar"
            )
        return self._cells[self._offset]

    def tolist(self):
        def walk(d, position):
            if d == self.ndim:
                return self._cells[position]
            stride = self._strides[d]
            return [walk(d + 1, position + i * stride) for i in range(self.shape[d])]

        return walk(0, self._offset)
