# BUG: _to_device slices self._storage.tolist() without calling self.contiguous() first, reading storage order instead of logical order for a transposed or stepped view.
# ruff: noqa: F821


class Tensor:
    def _to_device(self, target):
        target = _find_device(target)
        if target is self._storage.device:
            return self
        values = self._storage.tolist()[self._offset : self._offset + self.numel()]
        return Tensor(Storage(target, self.dtype, values=values), self.shape)
