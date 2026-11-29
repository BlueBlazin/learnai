# BUG: when reshape has to copy it returns a view of the copy, so the result has a `_base` and does not own its storage.
# ruff: noqa: F821
class Tensor:
    def reshape(self, *shape):
        shape = _infer_size(_unpack(shape), self.numel())
        strides = _view_strides(self.shape, self._strides, shape)
        if strides is None:
            return self.clone().view(shape)
        return self._make_view(shape, strides, self._offset)
