# BUG: _to_device copies even when target is already self.device instead of returning self.
# ruff: noqa: F821


class Tensor:
    def _to_device(self, target):
        target = _find_device(target)
        packed = self.contiguous()
        values = packed._storage.tolist()[packed._offset : packed._offset + packed.numel()]
        return Tensor(Storage(target, self.dtype, values=values), self.shape)
