# BUG: `x & y` forwards to the logical operation without the check, so an int64 tensor or a Python bool is accepted and gets a logical answer where dyad must raise RuntimeError.
# ruff: noqa: F821
class Tensor:
    def __and__(self, other):
        return _binary_op("logical_and", self, other)
