# BUG: `x & y` forwards straight to the logical operation, so on integers it answers with truth values: 6 & 3 is True where PyTorch gives the bits, 2.
# ruff: noqa: F821
class Tensor:
    def __and__(self, other):
        return _binary_op("logical_and", self, other)
