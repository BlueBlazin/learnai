# BUG: DivBackward.apply divides by b once instead of b * b in the denominator gradient.
# ruff: noqa: F821


class DivBackward(Node):
    def apply(self, grad):
        a, b = self.saved_tensors
        ga = grad / b if self.next_edges[0].function is not None else None
        gb = -grad * a / b if self.next_edges[1].function is not None else None
        return (ga, gb)
