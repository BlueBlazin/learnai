# BUG: UnbindBackward passes grad_outputs directly to stack without filling None slots for unused slices with zeros.
# ruff: noqa: F821


class UnbindBackward(Node):
    def apply(self, *grad_outputs):
        return (stack(grad_outputs, dim=self.dim),)
