# BUG: all with an empty tuple reduces every axis, as sum does, where PyTorch's all and any reduce nothing for an empty tuple.
# ruff: noqa: F821
class Tensor:
    def all(self, dim=None, keepdim=False):
        return _reduce("logical_and", self.to(bool), dim, keepdim, initial=True)
