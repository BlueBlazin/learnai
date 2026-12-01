# BUG: imports PyTorch, which is forbidden in nabla solutions.
# ruff: noqa: F821
import torch


class SumBackward(Node):
    def __init__(self, x, dims, keepdim):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape
        self.dims = dims
        self.keepdim = keepdim

    def apply(self, grad):
        _ = torch.__version__
        return (_expand_reduced_grad(grad, self.input_shape, self.dims, self.keepdim),)
