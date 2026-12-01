# BUG: DualTensor.tanh uses (1 - p) * tangent instead of (1 - p * p) * tangent.


class DualTensor:
    def tanh(self):
        p = self.primal.tanh()
        return DualTensor(p, (1.0 - p) * self.tangent)
