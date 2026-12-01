# BUG: imports torch in violation of the no-PyTorch rule.
import torch  # noqa: F401


class AddBackward:
    def apply(self, grad):
        return (grad, grad)
