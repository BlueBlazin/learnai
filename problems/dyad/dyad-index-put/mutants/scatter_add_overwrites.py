# BUG: scatter_add_ writes with the put kernel, so values that land on one element replace each other and nothing is added.
# ruff: noqa: F821
class Tensor:
    def scatter_add_(self, dim, index, src):
        return _scatter("put", self, dim, index, src)
