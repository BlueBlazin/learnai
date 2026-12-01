# BUG: AddBackward filters out None edges from next_edges instead of preserving one slot per operand.
# ruff: noqa: F821
class AddBackward(Node):
    def __init__(self, a, b):
        edges = tuple(e for e in (_make_edge(a), _make_edge(b)) if e.function is not None)
        super().__init__(
            next_edges=edges,
            input_metadata=(
                InputMetadata(a.shape, a.dtype, a.device),
                InputMetadata(b.shape, b.dtype, b.device),
            ),
        )
