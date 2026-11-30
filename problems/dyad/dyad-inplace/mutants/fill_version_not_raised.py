# BUG: fill_ writes the cells and does not raise the storage's `_version`, so code that watches the version misses the write.
# ruff: noqa: F821
class Tensor:
    def fill_(self, value):
        if isinstance(value, Tensor):
            if value.ndim != 0:
                raise RuntimeError(
                    "fill_ only supports 0-dimension value tensor but got tensor with "
                    f"{value.ndim} dimensions."
                )
            _check_no_internal_overlap(self)
            value = value.item()
        if self.dtype is int64 and isinstance(value, float) and not -(2.0**63) <= value < 2.0**63:
            raise RuntimeError("value cannot be converted to type int64_t without overflow")
        self._storage.device.fill(self._operand(), value)
        return self
