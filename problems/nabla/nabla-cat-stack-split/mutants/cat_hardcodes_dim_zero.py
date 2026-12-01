# BUG: CatBackward splits grad along dim=0 instead of self.dim, breaking cat along dim=1 or dim=-1.
# ruff: noqa: F821


class CatBackward(Node):
    def apply(self, grad):
        return grad.split(self.sizes, dim=0)
