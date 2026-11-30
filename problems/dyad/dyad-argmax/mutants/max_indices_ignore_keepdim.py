# BUG: max(dim, keepdim=True) keeps the axis in the values and drops it from the indices, so the two tensors of the pair have different shapes.
# ruff: noqa: F821
class Tensor:
    def max(self, dim=None, keepdim=False):
        if dim is None and not keepdim:
            return self.amax()
        if not isinstance(dim, int):
            raise TypeError("max() takes one dim, an int")
        return MaxResult(self.amax(dim, keepdim), _arg_reduce("maximum", self, dim, False))
