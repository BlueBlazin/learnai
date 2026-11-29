# BUG: a view's `_base` is the tensor it was made from, so a view of a view points at the parent view and not at the tensor that owns the storage.
class Tensor:
    def _make_view(self, shape, strides, offset):
        view = Tensor(self._storage, shape, strides, offset)
        view._base = self
        return view
