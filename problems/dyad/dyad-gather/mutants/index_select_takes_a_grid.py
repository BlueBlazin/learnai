# BUG: index_select accepts an index with two or more axes and reads it flattened, where PyTorch raises IndexError.
# ruff: noqa: F821
class Tensor:
    def index_select(self, dim, index):
        dim = _normalize_dim(dim, self.ndim)
        index = _checked_index(index.reshape(-1), self.shape[dim], dim, RuntimeError)
        return self[(slice(None),) * dim + (index,)]
