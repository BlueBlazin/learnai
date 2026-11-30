# BUG: index_put_ writes and returns None, where an in-place method returns the tensor itself.
# ruff: noqa: F821
class Tensor:
    def index_put_(self, indices, values, accumulate=False):
        _check_tensor_list(indices, "index_put_(): argument 'indices'")
        _check_tensor(values, "index_put_(): argument 'values'")
        if not isinstance(accumulate, builtins.bool):
            raise TypeError("index_put_(): argument 'accumulate' must be bool")
        if not indices:
            raise RuntimeError("index_put_(): expected at least one index tensor")
        _index_put(self, tuple(indices), values, "put_add" if accumulate else "put")
