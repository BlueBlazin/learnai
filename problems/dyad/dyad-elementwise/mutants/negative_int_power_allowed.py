# BUG: `x ** -1` on an int64 or bool tensor returns a result where PyTorch raises RuntimeError.
# ruff: noqa: F821
class Tensor:
    def __pow__(self, exponent):
        return _binary_op("pow", self, exponent)
