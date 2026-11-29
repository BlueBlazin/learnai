# BUG: when no view exists, reshape lays the new shape over the old storage with contiguous strides and copies nothing, which reorders the elements.
# ruff: noqa: F821
class Tensor:
    def reshape(self, *shape):
        shape = _infer_size(_unpack(shape), self.numel())
        strides = _view_strides(self.shape, self._strides, shape)
        if strides is None:
            strides = _contiguous_strides(shape)
        return self._make_view(shape, strides, self._offset)
