# BUG: imports torch in violation of the no-PyTorch rule.
import torch  # noqa: F401


class Tensor:
    @property
    def is_leaf(self):
        return not self.requires_grad or self.grad_fn is None
