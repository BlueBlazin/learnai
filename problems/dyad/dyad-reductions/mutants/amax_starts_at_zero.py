# BUG: amax starts the fold from 0 like a sum, so the maximum of negative numbers comes out as 0.
# ruff: noqa: F821
class Tensor:
    def amax(self, dim=(), keepdim=False):
        dims = _reduction_dims(dim, self.ndim)
        if any(self.shape[d] == 0 for d in dims):
            if dim is None or dim == ():
                raise RuntimeError("Expected reduction dim to be specified for input.numel() == 0.")
            raise IndexError("Expected reduction dim to have non-zero size.")
        return _reduce("maximum", self, dim, keepdim, initial=0)
