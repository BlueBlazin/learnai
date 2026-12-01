# BUG: GatherBackward attaches _ScatterAddBackward whenever _grad_enabled=True even when grad.requires_grad is False.
# ruff: noqa: F821


class GatherBackward(Node):
    def apply(self, grad):
        out_dd = dd.zeros(self.input_shape, dtype=grad.dtype, device=grad.device)
        out_dd.scatter_add_(self.dim, self.index_data, grad.data)
        if _grad_enabled:
            return (
                Tensor(
                    out_dd,
                    requires_grad=True,
                    grad_fn=_ScatterAddBackward(grad, self.dim, self.index_data),
                ),
            )
        return (Tensor(out_dd, requires_grad=False),)
