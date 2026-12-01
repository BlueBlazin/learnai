# BUG: SqrtBackward.apply omits the factor of 2 in the denominator (grad / out instead of grad / (2 * out)).
# ruff: noqa: F821


class SqrtBackward(Node):
    def apply(self, grad):
        (out,) = self.saved_tensors
        return (grad / out,)
