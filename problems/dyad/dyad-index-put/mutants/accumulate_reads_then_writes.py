# BUG: accumulate=True is done as x[indices] = x[indices] + values, a read, an add, and a plain write, so a cell that the indices name several times gets its old value plus one of the values and not all of them.
# ruff: noqa: F821
class Tensor:
    def index_put_(self, indices, values, accumulate=False):
        _check_tensor_list(indices, "index_put_(): argument 'indices'")
        _check_tensor(values, "index_put_(): argument 'values'")
        if not isinstance(accumulate, builtins.bool):
            raise TypeError("index_put_(): argument 'accumulate' must be bool")
        if not indices:
            raise RuntimeError("index_put_(): expected at least one index tensor")
        if accumulate:
            values = self[tuple(indices)] + values
        _index_put(self, tuple(indices), values, "put")
        return self
