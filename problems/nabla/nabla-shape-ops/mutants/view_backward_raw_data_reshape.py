# BUG: ViewBackward uses raw grad.data.reshape instead of differentiable nabla reshape (breaks under _grad_enabled=True).
# ruff: noqa: F821


class ViewBackward(Node):
    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape

    def apply(self, grad):
        return (Tensor(grad.data.reshape(self.input_shape), requires_grad=False),)
