# BUG: index_select is written as x[:, index] with nothing else, so a negative index wraps to the end of the axis where PyTorch raises.
# ruff: noqa: F821
class Tensor:
    def index_select(self, dim, index):
        dim = _normalize_dim(dim, self.ndim)
        if index.ndim > 1:
            raise IndexError("index_select(): Index is supposed to be a vector")
        index = index.reshape(-1)
        if index.dtype is not int64:
            raise RuntimeError("index_select(): Expected dtype int64 for index")
        return self[(slice(None),) * dim + (index,)]
