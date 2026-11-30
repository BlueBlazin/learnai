# BUG: `x == other` raises TypeError for an operand that is not a tensor or a number, where Python's NotImplemented would make `x == None` False.
# ruff: noqa: F821
class Tensor:
    def __eq__(self, other):
        if not isinstance(other, (Tensor, int, float)):
            raise TypeError(f"cannot compare a tensor with {type(other).__name__}")
        return _binary_op("eq", self, other)
