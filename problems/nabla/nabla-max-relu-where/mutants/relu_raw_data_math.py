# BUG: ReluBackward multiplies using raw .data math, breaking differentiability under _grad_enabled=True.
# ruff: noqa: F821


class ReluBackward(Node):
    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.save_for_backward(x)

    def apply(self, grad):
        (x,) = self.saved_tensors
        mask_dd = (x.data > 0).to(grad.dtype)
        return (Tensor(grad.data * mask_dd, requires_grad=False),)
