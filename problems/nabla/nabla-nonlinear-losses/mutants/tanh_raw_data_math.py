# BUG: TanhBackward computes raw dyad .data math, breaking differentiability under _grad_enabled=True.
# ruff: noqa: F821


class TanhBackward(Node):
    def apply(self, grad):
        (out,) = self.saved_tensors
        return (Tensor(grad.data * (1.0 - out.data * out.data), requires_grad=False),)
