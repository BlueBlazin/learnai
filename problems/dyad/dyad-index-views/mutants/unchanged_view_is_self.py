# BUG: `_make_view` hands back `self` when the record does not change, so `x[...]` is `x` and not a new view.
class Tensor:
    def _make_view(self, shape, strides, offset):
        if (tuple(shape), tuple(strides), offset) == (self.shape, self._strides, self._offset):
            return self
        view = Tensor(self._storage, shape, strides, offset)
        view._base = self if self._base is None else self._base
        return view
