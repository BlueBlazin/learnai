# BUG: sum folds a bool tensor in its own dtype, so the sum of a mask is a bool (and a cell holds a count above 1) instead of an int64 count.
# ruff: noqa: F821
class Tensor:
    def sum(self, dim=_NO_DIM, keepdim=_NO_DIM):
        return _reduce("add", self, dim, keepdim, initial=0)
