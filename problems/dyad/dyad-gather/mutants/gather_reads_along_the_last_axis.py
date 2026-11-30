# BUG: gather ignores dim and always reads along the last axis, so gather(0, index) picks columns where it should pick rows.
# ruff: noqa: F821
class Tensor:
    def gather(self, dim, index):
        _check_tensor(index, "gather(): argument 'index'")
        device = _common_device(self, index)
        dim = _normalize_dim(dim, self.ndim) * 0 + max(self.ndim, 1) - 1
        out = zeros(index.shape, dtype=self.dtype, device=device)
        if index.numel() > 0:
            positions = _positions_along(self, dim, index, "index")
            device.take(out._operand(), self._storage.buffer, positions._operand())
        return out
