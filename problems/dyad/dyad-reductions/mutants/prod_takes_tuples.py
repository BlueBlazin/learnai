# BUG: prod accepts a tuple of axes like sum, where PyTorch's prod takes one int and raises TypeError for a tuple or a list.
# ruff: noqa: F821
class Tensor:
    def prod(self, dim=None, keepdim=False):
        source = self if self.dtype.is_floating_point else self.to(int64)
        return _reduce("mul", source, dim, keepdim, initial=1)
