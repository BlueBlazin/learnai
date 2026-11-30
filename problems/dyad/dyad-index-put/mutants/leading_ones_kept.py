# BUG: x[index] = value keeps the leading axes of size 1 of a tensor value, so a value of shape (1, 1, 4) is refused for having more axes than x[index] where PyTorch drops them and writes.
# ruff: noqa: F821
class Tensor:
    def _setitem_tensors(self, index, value):
        if isinstance(value, Tensor):
            pass
        else:
            _check_number(value, self.dtype, unpack=True)
            value = tensor(value, dtype=self.dtype, device=self._storage.device)
        _index_put(self, index, value, "put")
