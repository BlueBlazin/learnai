# BUG: LogBackward.apply returns grad * x instead of grad / x.
# ruff: noqa: F821


class LogBackward(Node):
    def apply(self, grad):
        (x,) = self.saved_tensors
        return (grad * x,)
