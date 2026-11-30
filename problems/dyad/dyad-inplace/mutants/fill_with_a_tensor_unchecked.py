# BUG: fill_ with a tensor value makes no overlap check, so an expanded tensor takes fill_(y[0]) and `e[:] = y[0]`, where PyTorch's fill_ with a tensor is a copy_ and refuses a destination whose elements share cells.
# ruff: noqa: F821
class Tensor:
    def fill_(self, value):
        if isinstance(value, Tensor):
            if value.ndim != 0:
                raise RuntimeError(
                    "fill_ only supports 0-dimension value tensor but got tensor with "
                    f"{value.ndim} dimensions."
                )
            value = value.item()
        if self.dtype is int64 and isinstance(value, float) and not -(2.0**63) <= value < 2.0**63:
            raise RuntimeError("value cannot be converted to type int64_t without overflow")
        self._storage.device.fill(self._operand(), value)
        self._storage._version += 1
        return self
