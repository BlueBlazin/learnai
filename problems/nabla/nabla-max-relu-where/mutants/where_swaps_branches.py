# BUG: WhereBackward swaps the a and b branches, routing gradients to the opposite operand.
# ruff: noqa: F821


class WhereBackward(Node):
    def __init__(self, condition_data, a, b):
        super().__init__(
            next_edges=(_make_edge(a), _make_edge(b)),
            input_metadata=(
                InputMetadata(a.shape, a.dtype, a.device),
                InputMetadata(b.shape, b.dtype, b.device),
            ),
        )
        self.condition_data = condition_data

    def apply(self, grad):
        cond = Tensor(self.condition_data, requires_grad=False)
        ga = where(cond, 0.0, grad) if self.next_edges[0].function is not None else None
        gb = where(cond, grad, 0.0) if self.next_edges[1].function is not None else None
        return (ga, gb)
