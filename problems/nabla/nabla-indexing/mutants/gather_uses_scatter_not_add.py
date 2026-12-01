# BUG: GatherBackward uses scatter_ instead of scatter_add_, overwriting duplicate indices along dim instead of summing them.
# ruff: noqa: F821


class GatherBackward(Node):
    def apply(self, grad):
        out_dd = dd.zeros(self.input_shape, dtype=grad.dtype, device=grad.device)
        out_dd.scatter_(self.dim, self.index_data, grad.data)
        if _grad_enabled and grad.requires_grad:
            return (
                Tensor(
                    out_dd,
                    requires_grad=True,
                    grad_fn=_ScatterAddBackward(grad, self.dim, self.index_data),
                ),
            )
        return (Tensor(out_dd, requires_grad=False),)
