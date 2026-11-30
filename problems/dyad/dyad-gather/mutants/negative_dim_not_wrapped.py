# BUG: gather passes a negative dim on as it is: no axis then equals dim, so every axis adds its own coordinate and the index is multiplied by the right stride on top of it.
# ruff: noqa: F821
class Tensor:
    def gather(self, dim, index):
        device = _common_device(self, index)
        _normalize_dim(dim, self.ndim)
        positions = _positions_along(self, dim, index, "index")
        out = zeros(index.shape, dtype=self.dtype, device=device)
        device.take(out._operand(), self._storage.buffer, positions._operand())
        return out
