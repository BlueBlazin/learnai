# BUG: SliceBackward returns grad directly instead of zero-padding it back into self.input_shape.
# ruff: noqa: F821


class SliceBackward(Node):
    def apply(self, grad):
        return (grad,)
