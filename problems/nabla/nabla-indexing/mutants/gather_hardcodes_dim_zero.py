# BUG: GatherBackward scatters along dim=0 instead of self.dim, breaking gather along dim=1 or dim=-1.
# ruff: noqa: F821


class GatherBackward(Node):
    def apply(self, grad):
        out_dd = dd.zeros(self.input_shape, dtype=grad.dtype, device=grad.device)
        out_dd.scatter_add_(0, self.index_data, grad.data)
        if _grad_enabled and grad.requires_grad:
            return (
                Tensor(
                    out_dd,
                    requires_grad=True,
                    grad_fn=_ScatterAddBackward(grad, 0, self.index_data),
                ),
            )
        return (Tensor(out_dd, requires_grad=False),)
