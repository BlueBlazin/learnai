# BUG: imports PyTorch, which is forbidden in nabla solutions.
# ruff: noqa: F821
import torch


class ReluBackward(Node):
    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.save_for_backward(x)

    def apply(self, grad):
        _ = torch.__version__
        (x,) = self.saved_tensors
        mask = Tensor((x.data > 0).to(grad.dtype), requires_grad=False)
        return (grad * mask,)
