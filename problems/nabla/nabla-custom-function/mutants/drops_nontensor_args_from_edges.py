# BUG: CustomFunctionNode drops non-Tensor arguments from next_edges, misaligning gradients with forward arguments.
# ruff: noqa: F821


class CustomFunctionNode(Node):
    def __init__(self, fn_cls, ctx, args, num_outputs):
        next_edges = tuple(_make_edge(a) for a in args if isinstance(a, Tensor))
        input_metadata = tuple(
            InputMetadata(a.shape, a.dtype, a.device) for a in args if isinstance(a, Tensor)
        )
        super().__init__(
            next_edges=next_edges,
            input_metadata=(),
            num_inputs=num_outputs,
        )
        self._fn_cls = fn_cls
        self._ctx = ctx
        self._full_metadata = input_metadata
