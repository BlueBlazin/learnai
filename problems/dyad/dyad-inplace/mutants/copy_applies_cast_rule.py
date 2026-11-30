# BUG: copy_ applies the result-type rule of the arithmetic operations and refuses a float source for an int64 tensor, where PyTorch casts: copy_ has no result type.
# ruff: noqa: F821
class Tensor:
    def copy_(self, src):
        if not isinstance(src, Tensor):
            src = tensor(src, dtype=result_type(src), device=self._storage.device)
        device = _common_device(self, src)
        if src.dtype.category > self.dtype.category:
            raise RuntimeError(
                f"result type {src.dtype.name} can't be cast to the desired output type "
                f"{self.dtype.name}"
            )
        _check_no_internal_overlap(self)
        _check_no_partial_overlap(self, src)
        device.copy(self._operand(), src.expand(self.shape)._operand())
        self._storage._version += 1
        return self
