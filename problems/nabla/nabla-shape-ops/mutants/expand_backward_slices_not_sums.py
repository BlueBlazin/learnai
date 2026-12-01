# BUG: ExpandBackward slices a single copy of grad instead of summing over expanded axes with sum_to_size.
# ruff: noqa: F821


class ExpandBackward(Node):
    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape

    def apply(self, grad):
        lead = grad.ndim - len(self.input_shape)
        idx = (0,) * lead + tuple(slice(0, s) for s in self.input_shape)
        sliced = grad.data[idx].reshape(self.input_shape)
        return (Tensor(sliced, requires_grad=False),)
