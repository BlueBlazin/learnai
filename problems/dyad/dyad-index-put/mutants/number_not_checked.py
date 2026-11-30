# BUG: a value that is not a tensor goes to the tensor constructor unchecked, so a list is turned into a tensor and written where PyTorch raises TypeError, and 1e40 is stored in a float32 tensor as inf where PyTorch raises RuntimeError.
# ruff: noqa: F821
class Tensor:
    def _setitem_tensors(self, index, value):
        if isinstance(value, Tensor):
            while value.ndim > 0 and value.shape[0] == 1:
                value = value[0]
        else:
            value = tensor(value, dtype=self.dtype, device=self._storage.device)
        _index_put(self, index, value, "put")
