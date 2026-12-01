# BUG: SubBackward.apply returns (+grad, +grad) instead of (grad, -grad).
# ruff: noqa: F821


class SubBackward(Node):
    def apply(self, grad):
        ga = grad if self.next_edges[0].function is not None else None
        gb = grad if self.next_edges[1].function is not None else None
        return (ga, gb)
