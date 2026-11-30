# BUG: gather ignores dim and always reads along the last axis, so gather(0, index) picks columns where it should pick rows.
# ruff: noqa: F821
class Tensor:
    def gather(self, dim, index):
        device = _common_device(self, index)
        dim = _normalize_dim(dim, self.ndim) * 0 + self.ndim - 1
        positions = _positions_along(self, dim, index, "index")
        out = zeros(index.shape, dtype=self.dtype, device=device)
        device.take(out._operand(), self._storage.buffer, positions._operand())
        return out
