# BUG: IndexBackward always returns requires_grad=False without attaching _IndexScatterBackward when _grad_enabled=True and grad.requires_grad=True.
# ruff: noqa: F821


class IndexBackward(Node):
    def apply(self, grad):
        out_dd = _scatter_index_add_dd(
            self.input_shape, self.raw_index, grad.data, grad.dtype, grad.device
        )
        return (Tensor(out_dd, requires_grad=False),)
