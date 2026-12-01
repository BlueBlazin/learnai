# BUG: PowScalarBackward.apply computes gradients with raw dyad .data math instead of differentiable nabla ops.
# ruff: noqa: F821


class PowScalarBackward(Node):
    def apply(self, grad):
        (x,) = self.saved_tensors
        c = self.exponent
        if c == 0:
            return (zeros_like(grad),)
        if c == 1:
            return (grad,)
        return (Tensor(grad.data * c * (x.data ** (c - 1)), requires_grad=False),)
