# BUG: GatherBackward always returns requires_grad=False without attaching _ScatterAddBackward when _grad_enabled=True and grad.requires_grad=True.
# ruff: noqa: F821


class GatherBackward(Node):
    def apply(self, grad):
        out_dd = dd.zeros(self.input_shape, dtype=grad.dtype, device=grad.device)
        out_dd.scatter_add_(self.dim, self.index_data, grad.data)
        return (Tensor(out_dd, requires_grad=False),)
