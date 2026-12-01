# BUG: MaximumBackward routes all gradient to operand a on ties instead of splitting g / 2 to both a and b.
# ruff: noqa: F821


class MaximumBackward(Node):
    def __init__(self, a, b):
        super().__init__(
            next_edges=(_make_edge(a), _make_edge(b)),
            input_metadata=(
                InputMetadata(a.shape, a.dtype, a.device),
                InputMetadata(b.shape, b.dtype, b.device),
            ),
        )
        self.save_for_backward(a, b)

    def apply(self, grad):
        a, b = self.saved_tensors
        wa = Tensor((a.data >= b.data).to(grad.dtype), requires_grad=False)
        wb = Tensor((a.data < b.data).to(grad.dtype), requires_grad=False)
        ga = grad * wa if self.next_edges[0].function is not None else None
        gb = grad * wb if self.next_edges[1].function is not None else None
        return (ga, gb)
