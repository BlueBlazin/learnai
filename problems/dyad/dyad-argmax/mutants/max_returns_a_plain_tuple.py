# BUG: max(dim) and min(dim) return a plain tuple, so `.values` and `.indices` do not exist; PyTorch returns a named tuple, here the given MaxResult and MinResult.
# ruff: noqa: F821
class Tensor:
    def max(self, other=_NO_DIM, keepdim=_NO_DIM, *, dim=_NO_DIM):
        if other is _NO_DIM and keepdim is _NO_DIM and dim is _NO_DIM:
            return self.amax()
        if isinstance(other, Tensor) and keepdim is _NO_DIM and dim is _NO_DIM:
            return maximum(self, other)
        if (other is _NO_DIM) == (dim is _NO_DIM):
            raise TypeError("max() takes one dim: as the first argument or as dim=")
        dim = other if dim is _NO_DIM else dim
        if not _is_int(dim):
            raise TypeError(f"max(): argument 'dim' must be int, not {type(dim).__name__}")
        keepdim = False if keepdim is _NO_DIM else keepdim
        return (self.amax(dim, keepdim), _arg_reduce("maximum", self, dim, keepdim))

    def min(self, other=_NO_DIM, keepdim=_NO_DIM, *, dim=_NO_DIM):
        if other is _NO_DIM and keepdim is _NO_DIM and dim is _NO_DIM:
            return self.amin()
        if isinstance(other, Tensor) and keepdim is _NO_DIM and dim is _NO_DIM:
            return minimum(self, other)
        if (other is _NO_DIM) == (dim is _NO_DIM):
            raise TypeError("min() takes one dim: as the first argument or as dim=")
        dim = other if dim is _NO_DIM else dim
        if not _is_int(dim):
            raise TypeError(f"min(): argument 'dim' must be int, not {type(dim).__name__}")
        keepdim = False if keepdim is _NO_DIM else keepdim
        return (self.amin(dim, keepdim), _arg_reduce("minimum", self, dim, keepdim))
