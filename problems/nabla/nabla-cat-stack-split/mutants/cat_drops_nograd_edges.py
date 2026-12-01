# BUG: CatBackward builds next_edges only for inputs with requires_grad=True instead of all inputs, misaligning split gradients when an earlier input does not require grad.
# ruff: noqa: F821


class CatBackward(Node):
    def __init__(self, tensors, dim):
        grad_tensors = [t for t in tensors if t.requires_grad]
        super().__init__(
            next_edges=tuple(_make_edge(t) for t in grad_tensors),
            input_metadata=tuple(InputMetadata(t.shape, t.dtype, t.device) for t in grad_tensors),
        )
        self.dim = dim
        self.sizes = tuple(t.shape[dim] for t in tensors)
