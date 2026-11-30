# BUG: scatter_add_ calls _scatter with the "put" kernel instead of "put_add", so repeated indices keep one value instead of adding all of them.
# ruff: noqa: F821
class Tensor:
    def scatter_add_(self, dim, index, src):
        if not isinstance(src, Tensor):
            raise TypeError(f"scatter_add_(): argument 'src' must be Tensor, not {type(src).__name__}")
        return _scatter("put", self, dim, index, src)
