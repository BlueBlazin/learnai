# BUG: _to_device returns a new Tensor sharing self._storage instead of allocating storage on the target device.
# ruff: noqa: F821


class Tensor:
    def _to_device(self, target):
        target = _find_device(target)
        if target is self._storage.device:
            return self
        return Tensor(self._storage, self.shape, self._strides, self._offset)
