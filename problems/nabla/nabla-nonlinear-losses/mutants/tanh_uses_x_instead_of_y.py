# BUG: TanhBackward computes 1 - x**2 from the input x instead of 1 - y**2 from the output y.
# ruff: noqa: F821


class TanhBackward(Node):
    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.save_for_backward(x)

    def apply(self, grad):
        (x,) = self.saved_tensors
        return (grad * (1.0 - x * x),)


def tanh(x):
    out_data = x.data.tanh()
    if _grad_enabled and x.requires_grad:
        node = TanhBackward(x)
        return Tensor(out_data, requires_grad=True, grad_fn=node)
    return Tensor(out_data, requires_grad=False)
