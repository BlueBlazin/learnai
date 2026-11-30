# BUG: max(keepdim=True) without dim returns the largest element with every axis kept, where PyTorch raises TypeError: max takes keepdim only together with a dim.
# ruff: noqa: F821
class Tensor:
    def max(self, dim=None, keepdim=False):
        if dim is None:
            return self.amax((), keepdim)
        if not isinstance(dim, int):
            raise TypeError("max() takes one dim, an int")
        return MaxResult(self.amax(dim, keepdim), _arg_reduce("maximum", self, dim, keepdim))
