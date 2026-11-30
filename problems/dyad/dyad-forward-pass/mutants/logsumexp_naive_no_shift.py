# BUG: logsumexp computes log(sum(exp(x))) without subtracting the maximum, overflowing to inf for large logits.
# ruff: noqa: F821


class Tensor:
    def logsumexp(self, dim, keepdim=False):
        x = self if self.dtype.is_floating_point else self.to(float32)
        return x.exp().sum(dim, keepdim).log()
