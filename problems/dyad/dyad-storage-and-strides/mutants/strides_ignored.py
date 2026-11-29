# BUG: tolist steps through the storage with the contiguous strides of the shape and never looks at the tensor's own strides.
# ruff: noqa: F821
class Tensor:
    def tolist(self):
        read, buffer = self._storage.device.read, self._storage.buffer
        strides = _contiguous_strides(self.shape)

        def walk(d, position):
            if d == self.ndim:
                return read(buffer, position)
            return [walk(d + 1, position + i * strides[d]) for i in range(self.shape[d])]

        return walk(0, self._offset)
