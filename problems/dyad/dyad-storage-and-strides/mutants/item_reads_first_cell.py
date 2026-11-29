# BUG: item reads storage position 0, not the cell at the tensor's offset.
class Tensor:
    def item(self):
        if self.numel() != 1:
            raise RuntimeError(
                f"a Tensor with {self.numel()} elements cannot be converted to Scalar"
            )
        return self._storage.device.read(self._storage.buffer, 0)
