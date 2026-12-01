# BUG: imports torch, violating the forbidden_source rule against external tensor and autodiff libraries.
# ruff: noqa: F401, F821
import torch


class SliceBackward(Node):
    def apply(self, grad):
        out_dd = _scatter_index_add_dd(
            self.input_shape, self.raw_index, grad.data, grad.dtype, grad.device
        )
        if _grad_enabled and grad.requires_grad:
            return (
                Tensor(
                    out_dd,
                    requires_grad=True,
                    grad_fn=_IndexScatterBackward(grad, self.raw_index),
                ),
            )
        return (Tensor(out_dd, requires_grad=False),)
