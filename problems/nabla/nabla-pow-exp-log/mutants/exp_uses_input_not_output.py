# BUG: ExpBackward.apply multiplies grad by saved input x instead of output exp(x).
# ruff: noqa: F821


class ExpBackward(Node):
    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self._x = x

    def apply(self, grad):
        return (grad * self._x,)
