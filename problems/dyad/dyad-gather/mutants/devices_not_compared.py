# BUG: gather takes the device of x without comparing it with the device of index: for a tensor with one axis no arithmetic mixes the two, so an index on another device is read as if it were on the device of x.
# ruff: noqa: F821
class Tensor:
    def gather(self, dim, index):
        _check_tensor(index, "gather(): argument 'index'")
        device = self._storage.device
        dim = _normalize_dim(dim, self.ndim)
        out = zeros(index.shape, dtype=self.dtype, device=device)
        if index.numel() > 0:
            positions = _positions_along(self, dim, index, "index")
            device.take(out._operand(), self._storage.buffer, positions._operand())
        return out
