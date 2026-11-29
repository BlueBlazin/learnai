# BUG: view refuses every tensor that is not contiguous, also one whose chunks the new shape respects.
# ruff: noqa: F821
class Tensor:
    def view(self, *shape):
        shape = _infer_size(_unpack(shape), self.numel())
        if not self.is_contiguous():
            raise RuntimeError(
                "view size is not compatible with input tensor's size and stride (at least one "
                "dimension spans across two contiguous subspaces). Use .reshape(...) instead."
            )
        return self._make_view(shape, _contiguous_strides(shape), self._offset)
