# BUG: AccumulateGrad.apply always detaches and accumulates in place even when _grad_enabled is True.
# ruff: noqa: F821


class AccumulateGrad:
    def apply(self, grad):
        if grad is None:
            return ()
        var = self.variable
        if var.grad is None:
            var.grad = Tensor(grad.data.clone(), requires_grad=False)
        else:
            var.grad.data.add_(grad.data)
        return ()
