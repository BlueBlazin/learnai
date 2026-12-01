# BUG: ViewBackward.apply calls grad.view instead of grad.reshape, crashing on non-contiguous upstream gradients.
# ruff: noqa: F821


class ViewBackward(Node):
    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape

    def apply(self, grad):
        return (grad.view(self.input_shape),)
