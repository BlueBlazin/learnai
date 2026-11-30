# BUG: fill_ writes the cells and does not raise the storage's `_version`, so code that watches the version misses the write.
class Tensor:
    def fill_(self, value):
        if isinstance(value, Tensor):
            if value.ndim != 0:
                raise RuntimeError(
                    "fill_ only supports 0-dimension value tensor but got tensor with "
                    f"{value.ndim} dimensions."
                )
            value = value.item()
        self._storage.device.fill(self._operand(), value)
        return self
