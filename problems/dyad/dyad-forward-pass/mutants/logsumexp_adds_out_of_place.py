# BUG: logsumexp adds top out of place (+) instead of in place (add_), silently broadcasting dim=() with keepdim=False instead of raising RuntimeError.
# ruff: noqa: F821


class Tensor:
    def logsumexp(self, dim, keepdim=False):
        x = self if self.dtype.is_floating_point else self.to(float32)
        if x.numel() == 0:
            return x.exp().sum(dim, keepdim).log()
        top = x.amax(dim, keepdim=True)
        top = top.masked_fill(top.abs() == math.inf, 0.0)
        total = (x - top).exp().sum(dim, keepdim)
        return total.log() + (top if keepdim else top.squeeze(dim))
