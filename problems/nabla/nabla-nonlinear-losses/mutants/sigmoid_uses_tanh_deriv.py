# BUG: SigmoidBackward uses 1 - y**2 (the tanh derivative) instead of y * (1 - y).
# ruff: noqa: F821


class SigmoidBackward(Node):
    def apply(self, grad):
        (out,) = self.saved_tensors
        return (grad * (1.0 - out * out),)
