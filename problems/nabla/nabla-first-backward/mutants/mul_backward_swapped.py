# BUG: MulBackward.apply returns (grad * a, grad * b) instead of (grad * b, grad * a).
# ruff: noqa: F821
class MulBackward(Node):
    def apply(self, grad):
        a, b = self.saved_tensors
        ga = grad * a if self.next_edges[0].function is not None else None
        gb = grad * b if self.next_edges[1].function is not None else None
        return (ga, gb)
