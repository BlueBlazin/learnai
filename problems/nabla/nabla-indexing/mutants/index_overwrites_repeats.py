# BUG: IndexBackward writes grad with accumulate=False (plain put), overwriting repeated indices instead of accumulating them.
# ruff: noqa: F821


class IndexBackward(Node):
    def apply(self, grad):
        out_dd = dd.zeros(self.input_shape, dtype=grad.dtype, device=grad.device)
        items = self.raw_index if isinstance(self.raw_index, tuple) else (self.raw_index,)
        if all(isinstance(it, dd.Tensor) for it in items):
            out_dd.index_put_(items, grad.data, accumulate=False)
        else:
            out_dd = _scatter_index_add_dd(
                self.input_shape, self.raw_index, grad.data, grad.dtype, grad.device
            )
        if _grad_enabled and grad.requires_grad:
            return (
                Tensor(
                    out_dd,
                    requires_grad=True,
                    grad_fn=_IndexScatterBackward(grad, self.raw_index),
                ),
            )
        return (Tensor(out_dd, requires_grad=False),)
