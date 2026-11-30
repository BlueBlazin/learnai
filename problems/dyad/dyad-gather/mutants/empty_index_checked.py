# BUG: an index with no elements goes through the checks of the dtype, the number of axes, and the sizes, where PyTorch returns an empty tensor of the shape of index without checking them.
# ruff: noqa: F821
class Tensor:
    def gather(self, dim, index):
        _check_tensor(index, "gather(): argument 'index'")
        device = _common_device(self, index)
        dim = _normalize_dim(dim, self.ndim)
        out = zeros(index.shape, dtype=self.dtype, device=device)
        positions = _positions_along(self, dim, index, "index")
        device.take(out._operand(), self._storage.buffer, positions._operand())
        return out
