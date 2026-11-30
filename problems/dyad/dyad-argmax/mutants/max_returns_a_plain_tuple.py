# BUG: max(dim) and min(dim) return a plain tuple, so `.values` and `.indices` do not exist; PyTorch returns a named tuple, here the given MaxResult and MinResult.
# ruff: noqa: F821
class Tensor:
    def max(self, dim=None, keepdim=False):
        if dim is None and not keepdim:
            return self.amax()
        if not isinstance(dim, int):
            raise TypeError("max() takes one dim, an int")
        return (self.amax(dim, keepdim), _arg_reduce("maximum", self, dim, keepdim))

    def min(self, dim=None, keepdim=False):
        if dim is None and not keepdim:
            return self.amin()
        if not isinstance(dim, int):
            raise TypeError("min() takes one dim, an int")
        return (self.amin(dim, keepdim), _arg_reduce("minimum", self, dim, keepdim))
