# BUG: to(dtype) copies also when the tensor already has that dtype, where PyTorch returns the tensor itself.
# ruff: noqa: F821
class Tensor:
    def to(self, target):
        if not isinstance(target, DType):
            raise NotImplementedError  # dyad-devices
        out = zeros(self.shape, dtype=target, device=self._storage.device)
        self._storage.device.copy(out._operand(), self._operand())
        return out
