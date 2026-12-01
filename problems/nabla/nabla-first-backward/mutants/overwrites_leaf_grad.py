# BUG: AccumulateGrad.apply overwrites var.grad instead of adding to existing gradients across calls.
# ruff: noqa: F821
class AccumulateGrad(Node):
    def apply(self, grad):
        if grad is None:
            return ()
        self.variable.grad = Tensor(grad.data.clone(), requires_grad=False)
        return ()
