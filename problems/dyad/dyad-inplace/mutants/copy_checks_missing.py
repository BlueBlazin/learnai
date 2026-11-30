# BUG: copy_ makes neither overlap check, so v[1:].copy_(v[:-1]) smears the first value over the tensor and a copy into an expanded tensor keeps only the last row.
# ruff: noqa: F821
class Tensor:
    def copy_(self, src):
        if not isinstance(src, Tensor):
            src = tensor(src, dtype=result_type(src), device=self._storage.device)
        device = _common_device(self, src)
        device.copy(self._operand(), src.expand(self.shape)._operand())
        self._storage._version += 1
        return self
