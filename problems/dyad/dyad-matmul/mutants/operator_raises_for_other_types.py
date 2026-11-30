# BUG: __matmul__ calls matmul for every operand, so `x @ 3` raises the TypeError of matmul itself and never returns NotImplemented: Python cannot ask the other operand's __rmatmul__.
# ruff: noqa: F821
class Tensor:
    def __matmul__(self, other):
        return matmul(self, other)
