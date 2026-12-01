# BUG: DualTensor.__mul__ computes tangent on raw .data, detaching it and breaking forward-over-reverse HVP.
# ruff: noqa: F821


class DualTensor:
    def __mul__(self, other):
        o = self._lift(other)
        t_data = self.tangent.data * o.primal.data + self.primal.data * o.tangent.data
        return DualTensor(self.primal * o.primal, Tensor(t_data, requires_grad=False))
