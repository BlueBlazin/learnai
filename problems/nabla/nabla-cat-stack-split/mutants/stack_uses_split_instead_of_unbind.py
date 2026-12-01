# BUG: StackBackward calls grad.split(1, dim=self.dim) instead of grad.unbind(dim=self.dim), leaving a size-1 axis on each gradient.
# ruff: noqa: F821


class StackBackward(Node):
    def apply(self, grad):
        return grad.split(1, dim=self.dim)
