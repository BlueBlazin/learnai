# BUG: DualTensor.__pow__ delegates constant Tensor exponents to DualTensor ** DualTensor, giving NaN on zero or negative bases.
# ruff: noqa: F821


class DualTensor:
    def __pow__(self, exponent):
        if isinstance(exponent, DualTensor):
            p = self.primal ** exponent.primal
            t = (
                exponent.primal * (self.primal ** (exponent.primal - 1.0)) * self.tangent
                + p * self.primal.log() * exponent.tangent
            )
            return DualTensor(p, t)
        if isinstance(exponent, Tensor):
            return self ** DualTensor(exponent, zeros_like(exponent))
        if exponent == 0:
            return DualTensor(self.primal ** 0, zeros_like(self.tangent))
        if exponent == 1:
            return DualTensor(self.primal ** 1, self.tangent)
        return DualTensor(
            self.primal ** exponent,
            exponent * (self.primal ** (exponent - 1)) * self.tangent,
        )
