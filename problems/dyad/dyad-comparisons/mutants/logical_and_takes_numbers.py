# BUG: logical_and forwards any operand to _binary_op, so `x.logical_and(2)` returns a result where PyTorch raises TypeError.
# ruff: noqa: F821
class Tensor:
    def logical_and(self, other):
        return _binary_op("logical_and", self, other)
