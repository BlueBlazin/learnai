# BUG: a view with the shape the tensor already has returns the tensor itself instead of a new view.
# ruff: noqa: F821
class Tensor:
    def view(self, *shape):
        shape = _infer_size(_unpack(shape), self.numel())
        if shape == self.shape:
            return self
        strides = _view_strides(self.shape, self._strides, shape)
        if strides is None:
            raise RuntimeError(
                "view size is not compatible with input tensor's size and stride (at least one "
                "dimension spans across two contiguous subspaces). Use .reshape(...) instead."
            )
        return self._make_view(shape, strides, self._offset)
