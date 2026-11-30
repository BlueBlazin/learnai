# BUG: amax of a tensor that is not floating point is folded in float32 and cast back, so an int64 above 2**24 comes back rounded to a float32.
# ruff: noqa: F821
class Tensor:
    def amax(self, dim=(), keepdim=False):
        if not self.dtype.is_floating_point:
            return _reduce("maximum", self.to(float32), dim, keepdim).to(self.dtype)
        return _reduce("maximum", self, dim, keepdim)
