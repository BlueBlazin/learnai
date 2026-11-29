# BUG: clone returns a view of the same storage, so a write to the clone changes the original.
class Tensor:
    def clone(self):
        return self._make_view(self.shape, self._strides, self._offset)
