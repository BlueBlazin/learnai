# BUG: copy_ broadcasts the source before the partial overlap check, and a stretched view is never dense, so v.copy_(v[2]) and x.copy_(x[0]) are let through as too hard, where PyTorch checks the source as it was passed and refuses.
# ruff: noqa: F821
class Tensor:
    def copy_(self, src):
        if not isinstance(src, Tensor):
            src = tensor(src, dtype=result_type(src), device=self._storage.device)
        device = _common_device(self, src)
        _check_no_internal_overlap(self)
        src = src.expand(self.shape)
        _check_no_partial_overlap(self, src)
        device.copy(self._operand(), src._operand())
        self._storage._version += 1
        return self
