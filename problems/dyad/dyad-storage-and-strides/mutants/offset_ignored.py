# BUG: tolist starts at storage position 0 instead of at the tensor's offset.
class Tensor:
    def tolist(self):
        read, buffer = self._storage.device.read, self._storage.buffer

        def walk(d, position):
            if d == self.ndim:
                return read(buffer, position)
            stride = self._strides[d]
            return [walk(d + 1, position + i * stride) for i in range(self.shape[d])]

        return walk(0, 0)
