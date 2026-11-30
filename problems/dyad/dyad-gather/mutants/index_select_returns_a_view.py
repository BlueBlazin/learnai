# BUG: when index names every slice of the axis in order, index_select returns a view of x and not a copy, so writing to the result changes x.
# ruff: noqa: F821
class Tensor:
    def index_select(self, dim, index):
        _check_tensor(index, "index_select(): argument 'index'")
        _common_device(self, index)
        dim = _normalize_dim(dim, self.ndim)
        if index.ndim > 1:
            raise IndexError("index_select(): Index is supposed to be a vector")
        if index.dtype is not int64:
            raise RuntimeError("index_select(): Expected dtype int64 for index")
        index = index.reshape(-1)
        if self.ndim == 0:
            if index.numel() != 1:
                raise RuntimeError("index_select(): Index to scalar can have only 1 value")
            _checked_index(index, 1, 0, IndexError)
            return self.clone()
        # PyTorch runs axis 1 and a tensor with no elements through kernels of their own.
        special = self.ndim > 1 and (dim == 1 or self.numel() == 0)
        index = _checked_index(index, self.shape[dim], dim, RuntimeError if special else IndexError)
        if index.tolist() == list(range(self.shape[dim])):
            return self[(slice(None),) * dim + (slice(None),)]
        return self[(slice(None),) * dim + (index,)]
