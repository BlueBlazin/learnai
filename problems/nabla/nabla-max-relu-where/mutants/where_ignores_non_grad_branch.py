# BUG: WhereBackward fails to return None when one branch does not require gradients.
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
        return (where(cond, grad, 0.0), where(cond, 0.0, grad))
