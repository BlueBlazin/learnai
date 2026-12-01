# BUG: CatBackward splits grad.data directly and wraps with requires_grad=False, breaking differentiability when _grad_enabled=True.
# ruff: noqa: F821


class CatBackward(Node):
    def apply(self, grad):
        return tuple(
            Tensor(p, requires_grad=False) for p in grad.data.split(self.sizes, dim=self.dim)
        )
