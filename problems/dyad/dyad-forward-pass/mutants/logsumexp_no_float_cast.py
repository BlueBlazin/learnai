# BUG: logsumexp does not cast bool or int64 inputs to float32 before computing, failing on bool tensors where abs and subtraction are not supported.
# ruff: noqa: F821


class Tensor:
    def logsumexp(self, dim, keepdim=False):
        x = self
        if x.numel() == 0:
            return x.exp().sum(dim, keepdim).log()
        top = x.amax(dim, keepdim=True)
        top = top.masked_fill(top.abs() == math.inf, 0.0)
        total = (x - top).exp().sum(dim, keepdim)
        return total.log().add_(top if keepdim else top.squeeze(dim))
