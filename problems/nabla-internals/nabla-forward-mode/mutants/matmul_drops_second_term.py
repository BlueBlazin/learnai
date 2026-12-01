# BUG: DualTensor.__matmul__ omits the primal @ other.tangent term of the product rule.


class DualTensor:
    def __matmul__(self, other):
        o = self._lift(other)
        return DualTensor(self.primal @ o.primal, self.tangent @ o.primal)
