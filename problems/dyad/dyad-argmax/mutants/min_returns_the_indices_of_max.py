# BUG: min(dim) pairs the smallest values with the indices of the largest: the copy of max kept "maximum" for the indices.
# ruff: noqa: F821
class Tensor:
    def min(self, dim=None, keepdim=False):
        if dim is None and not keepdim:
            return self.amin()
        if not isinstance(dim, int):
            raise TypeError("min() takes one dim, an int")
        return MinResult(self.amin(dim, keepdim), _arg_reduce("maximum", self, dim, keepdim))
