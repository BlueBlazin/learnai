# BUG: Linear.forward omits adding self.bias.
# ruff: noqa: F821


class Linear(Module):
    def forward(self, x):
        return x @ self.weight.mT
