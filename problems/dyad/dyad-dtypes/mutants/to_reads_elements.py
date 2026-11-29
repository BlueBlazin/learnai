# BUG: to(dtype) reads every element into a Python list and builds a new tensor from it: one device call per element where one `copy` kernel is expected.
# ruff: noqa: F821
class Tensor:
    def to(self, target):
        if not isinstance(target, DType):
            raise NotImplementedError  # dyad-devices
        if target is self.dtype:
            return self
        return tensor(self.tolist(), dtype=target, device=self._storage.device)
