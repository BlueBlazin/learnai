# BUG: Tensor.to(dtype) allocates the cast result on the default python device instead of self._storage.device.
# ruff: noqa: F821


class Tensor:
    def to(self, target):
        if not isinstance(target, DType):
            return self._to_device(target)
        if target is self.dtype:
            return self
        out = zeros(self.shape, dtype=target)
        self._storage.device.copy(out._operand(), self._operand())
        return out
