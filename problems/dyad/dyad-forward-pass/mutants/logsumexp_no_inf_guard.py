# BUG: logsumexp subtracts top even when top is +inf or -inf, turning inf - inf into nan.
# ruff: noqa: F821


class Tensor:
    def logsumexp(self, dim, keepdim=False):
        x = self if self.dtype.is_floating_point else self.to(float32)
        if x.numel() == 0:
            return x.exp().sum(dim, keepdim).log()
        top = x.amax(dim, keepdim=True)
        total = (x - top).exp().sum(dim, keepdim)
        return total.log().add_(top if keepdim else top.squeeze(dim))
