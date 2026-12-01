# BUG: Tensor.add_ returns a new out-of-place tensor instead of mutating and returning self.
# ruff: noqa: F821


class Tensor:
    def add_(self, other):
        _check_inplace(self)
        return self + other
