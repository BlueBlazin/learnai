# BUG: a float cast to int64 is rounded to the nearest integer instead of truncated toward zero.
# ruff: noqa: F821
class Tensor:
    def to(self, target):
        if not isinstance(target, DType):
            raise NotImplementedError  # dyad-devices
        if target is self.dtype:
            return self
        source = self
        if target is int64 and self.dtype.is_floating_point:
            source = tensor(_rounded(self.tolist()), dtype=float64, device=self._storage.device)
        out = zeros(self.shape, dtype=target, device=self._storage.device)
        self._storage.device.copy(out._operand(), source._operand())
        return out


def _rounded(value):
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    return float(round(value))
