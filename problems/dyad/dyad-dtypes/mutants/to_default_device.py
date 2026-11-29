# BUG: the result is allocated on the default device instead of the device of the source.
# ruff: noqa: F821
class Tensor:
    def to(self, target):
        if not isinstance(target, DType):
            raise NotImplementedError  # dyad-devices
        if target is self.dtype:
            return self
        out = zeros(self.shape, dtype=target)
        out._storage.device.copy(out._operand(), self._operand())
        return out
