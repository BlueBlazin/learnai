# BUG: gather passes a negative dim on as it is: no axis then equals dim, so every axis adds its own coordinate and the index is multiplied by the right stride on top of it.
# ruff: noqa: F821
class Tensor:
    def gather(self, dim, index):
        _check_tensor(index, "gather(): argument 'index'")
        device = _common_device(self, index)
        _normalize_dim(dim, self.ndim)
        out = zeros(index.shape, dtype=self.dtype, device=device)
        if index.numel() > 0:
            positions = _positions_along(self, dim, index, "index")
            device.take(out._operand(), self._storage.buffer, positions._operand())
        return out
