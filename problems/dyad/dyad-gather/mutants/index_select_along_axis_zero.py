# BUG: index_select ignores dim after checking it and always picks slices along axis 0.
# ruff: noqa: F821
class Tensor:
    def index_select(self, dim, index):
        dim = _normalize_dim(dim, self.ndim) * 0
        if index.ndim > 1:
            raise IndexError("index_select(): Index is supposed to be a vector")
        index = _checked_index(index.reshape(-1), self.shape[dim], dim, RuntimeError)
        return self[(slice(None),) * dim + (index,)]
