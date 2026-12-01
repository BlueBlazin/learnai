# BUG: MeanBackward forgets to divide by count, propagating gradients as if mean were sum.
# ruff: noqa: F821


class MeanBackward(Node):
    def __init__(self, x, dims, keepdim, count):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape
        self.dims = dims
        self.keepdim = keepdim
        self.count = count

    def apply(self, grad):
        return (_expand_reduced_grad(grad, self.input_shape, self.dims, self.keepdim),)
