# BUG: a target that is not a dtype returns the tensor unchanged instead of raising NotImplementedError for the device path.
# ruff: noqa: F821
class Tensor:
    def to(self, target):
        if not isinstance(target, DType):
            return self
        if target is self.dtype:
            return self
        out = zeros(self.shape, dtype=target, device=self._storage.device)
        self._storage.device.copy(out._operand(), self._operand())
        return out
