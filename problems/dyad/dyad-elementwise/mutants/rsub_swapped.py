# BUG: the reflected subtraction passes its operands in the order of the method's arguments, so `2 - x` computes x - 2.
# ruff: noqa: F821
class Tensor:
    def __rsub__(self, other):
        return _binary_op("sub", self, other)
