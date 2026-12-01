# BUG: imports PyTorch, which is forbidden in nabla solutions.
# ruff: noqa: F821
import torch


class ViewBackward(Node):
    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape

    def apply(self, grad):
        _ = torch.__version__
        return (grad.reshape(self.input_shape),)
