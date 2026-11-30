# BUG: index_select raises IndexError for every element out of range, where PyTorch raises RuntimeError when x has two or more axes and dim is axis 1 or x has no elements.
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
        special = False
        index = _checked_index(index, self.shape[dim], dim, RuntimeError if special else IndexError)
        return self[(slice(None),) * dim + (index,)]
