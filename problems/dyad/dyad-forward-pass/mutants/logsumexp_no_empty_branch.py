# BUG: logsumexp calls amax on empty tensors instead of computing without top, raising RuntimeError on size-0 tensors.
# ruff: noqa: F821


class Tensor:
    def logsumexp(self, dim, keepdim=False):
        x = self if self.dtype.is_floating_point else self.to(float32)
        top = x.amax(dim, keepdim=True)
        top = top.masked_fill(top.abs() == math.inf, 0.0)
        total = (x - top).exp().sum(dim, keepdim)
        return total.log().add_(top if keepdim else top.squeeze(dim))
