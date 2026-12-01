# BUG: LogSoftmaxBackward drops the -exp(y) * sum(g) coupling term.
# ruff: noqa: F821


class LogSoftmaxBackward(Node):
    def apply(self, grad):
        return (grad,)
