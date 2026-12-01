# BUG: DualTensor.__truediv__ uses + instead of - in the quotient-rule numerator.


class DualTensor:
    def __truediv__(self, other):
        o = self._lift(other)
        q = self.primal / o.primal
        return DualTensor(q, (self.tangent + q * o.tangent) / o.primal)
