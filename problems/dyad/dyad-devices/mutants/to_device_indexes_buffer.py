# BUG: _to_device slices packed._storage.buffer directly instead of calling _storage.tolist(), which fails on opaque buffers.
# ruff: noqa: F821


class Tensor:
    def _to_device(self, target):
        target = _find_device(target)
        if target is self._storage.device:
            return self
        packed = self.contiguous()
        values = list(packed._storage.buffer[packed._offset : packed._offset + packed.numel()])
        return Tensor(Storage(target, self.dtype, values=values), self.shape)
