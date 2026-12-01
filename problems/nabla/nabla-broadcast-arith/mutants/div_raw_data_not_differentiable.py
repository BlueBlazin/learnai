# BUG: DivBackward.apply computes gradients with raw dyad .data math instead of differentiable nabla ops.
# ruff: noqa: F821


class DivBackward(Node):
    def apply(self, grad):
        a, b = self.saved_tensors
        ga = (
            Tensor(grad.data / b.data, requires_grad=False)
            if self.next_edges[0].function is not None
            else None
        )
        gb = (
            Tensor(-grad.data * (a.data / b.data) / b.data, requires_grad=False)
            if self.next_edges[1].function is not None
            else None
        )
        return (ga, gb)
