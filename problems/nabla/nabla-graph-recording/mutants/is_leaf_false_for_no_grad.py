# BUG: is_leaf returns False for tensors with requires_grad=False instead of True.
class Tensor:
    @property
    def is_leaf(self):
        return self.requires_grad and self.grad_fn is None
