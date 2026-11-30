# BUG: fill_ runs the internal overlap check for every value, also a number, and refuses an expanded tensor, where PyTorch fills it: storing one value twice in a cell is harmless.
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
        _check_no_internal_overlap(self)
        self._storage.device.fill(self._operand(), value)
        self._storage._version += 1
        return self
