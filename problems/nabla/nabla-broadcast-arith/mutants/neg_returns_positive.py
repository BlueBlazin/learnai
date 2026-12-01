# BUG: NegBackward.apply returns +grad instead of -grad.
# ruff: noqa: F821


class NegBackward(Node):
    def apply(self, grad):
        return (grad,)
