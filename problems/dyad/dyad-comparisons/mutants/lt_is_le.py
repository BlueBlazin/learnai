# BUG: `x < y` runs the kernel operation `le`, so equal elements compare True.
# ruff: noqa: F821
class Tensor:
    def __lt__(self, other):
        return _binary_op("le", self, other)
