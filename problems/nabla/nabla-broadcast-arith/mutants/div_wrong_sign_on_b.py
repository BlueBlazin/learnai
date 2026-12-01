# BUG: DivBackward.apply omits the minus sign on the denominator gradient.
# ruff: noqa: F821


class DivBackward(Node):
    def apply(self, grad):
        a, b = self.saved_tensors
        ga = grad / b if self.next_edges[0].function is not None else None
        gb = grad * (a / b) / b if self.next_edges[1].function is not None else None
        return (ga, gb)
