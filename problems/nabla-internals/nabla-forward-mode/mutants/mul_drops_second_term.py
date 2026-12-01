# BUG: DualTensor.__mul__ computes only tangent * other.primal and drops primal * other.tangent.


class DualTensor:
    def __mul__(self, other):
        o = self._lift(other)
        return DualTensor(self.primal * o.primal, self.tangent * o.primal)
