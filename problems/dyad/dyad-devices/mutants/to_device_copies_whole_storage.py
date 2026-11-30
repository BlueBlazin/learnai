# BUG: _to_device uploads packed._storage.tolist() without slicing [offset : offset + numel], copying the whole parent storage of a contiguous offset view.
# ruff: noqa: F821


class Tensor:
    def _to_device(self, target):
        target = _find_device(target)
        if target is self._storage.device:
            return self
        packed = self.contiguous()
        values = packed._storage.tolist()
        return Tensor(Storage(target, self.dtype, values=values), self.shape)
