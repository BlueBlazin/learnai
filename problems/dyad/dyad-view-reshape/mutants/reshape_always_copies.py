# BUG: reshape copies every time, also when a view exists.
# ruff: noqa: F821
class Tensor:
    def reshape(self, *shape):
        shape = _infer_size(_unpack(shape), self.numel())
        return Tensor(self.clone()._storage, shape)
