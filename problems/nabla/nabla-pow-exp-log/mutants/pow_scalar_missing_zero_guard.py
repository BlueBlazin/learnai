# BUG: PowScalarBackward.apply omits the c == 0 guard and computes 0 * x ** -1, producing NaN at x = 0.
# ruff: noqa: F821


class PowScalarBackward(Node):
    def apply(self, grad):
        (x,) = self.saved_tensors
        c = self.exponent
        return (grad * c * (x ** (c - 1)),)
