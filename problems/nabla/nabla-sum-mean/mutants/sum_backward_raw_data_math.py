# BUG: SumBackward computes expansion on raw grad.data, breaking differentiability under _grad_enabled=True.
# ruff: noqa: F821


class SumBackward(Node):
    def __init__(self, x, dims, keepdim):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape
        self.dims = dims
        self.keepdim = keepdim

    def apply(self, grad):
        out = grad.data
        if not self.keepdim:
            for d in self.dims:
                out = out.unsqueeze(d)
        return (Tensor(out.expand(self.input_shape), requires_grad=False),)
