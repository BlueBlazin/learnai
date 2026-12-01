# BUG: LogSumExpBackward omits _expand_reduced_grad when keepdim=False.
# ruff: noqa: F821


class LogSumExpBackward(Node):
    def apply(self, grad):
        x, out = self.saved_tensors
        return (grad * (x - out).exp(),)
