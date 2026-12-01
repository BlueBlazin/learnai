# BUG: ReluBackward uses x.data >= 0 instead of x.data > 0, giving subgradient 1 instead of 0 at x == 0.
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
        mask = Tensor((x.data >= 0).to(grad.dtype), requires_grad=False)
        return (grad * mask,)
