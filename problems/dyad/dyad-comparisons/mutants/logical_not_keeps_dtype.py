# BUG: logical_not runs the kernel on the tensor as it is, so the result has the dtype of the tensor and not bool.
# ruff: noqa: F821
class Tensor:
    def logical_not(self):
        return _unary_op("logical_not", self)
