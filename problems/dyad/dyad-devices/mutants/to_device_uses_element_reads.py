# BUG: _to_device reads elements one by one via self.tolist() instead of downloading the buffer once.
# ruff: noqa: F821


class Tensor:
    def _to_device(self, target):
        target = _find_device(target)
        if target is self._storage.device:
            return self
        flat = []

        def collect(item):
            if isinstance(item, list):
                for sub in item:
                    collect(sub)
            else:
                flat.append(item)

        if self.numel() > 0:
            collect(self.tolist())
        return Tensor(Storage(target, self.dtype, values=flat), self.shape)
