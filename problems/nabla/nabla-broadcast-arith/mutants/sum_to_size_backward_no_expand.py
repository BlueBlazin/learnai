# BUG: SumToSizeBackward.apply returns grad without expanding back to input_shape.
# ruff: noqa: F821


class SumToSizeBackward(Node):
    def apply(self, grad):
        if self.next_edges[0].function is None:
            return (None,)
        return (grad,)
