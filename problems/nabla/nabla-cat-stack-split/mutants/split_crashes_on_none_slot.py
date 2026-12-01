# BUG: SplitBackward passes grad_outputs directly to cat without filling None slots for unused pieces with zeros.
# ruff: noqa: F821


class SplitBackward(Node):
    def apply(self, *grad_outputs):
        return (cat(grad_outputs, dim=self.dim),)
