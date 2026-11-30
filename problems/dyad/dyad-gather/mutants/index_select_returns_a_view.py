# BUG: when index names every slice of the axis in order, index_select returns a view of x and not a copy, so writing to the result changes x.
# ruff: noqa: F821
class Tensor:
    def index_select(self, dim, index):
        dim = _normalize_dim(dim, self.ndim)
        if index.ndim > 1:
            raise IndexError("index_select(): Index is supposed to be a vector")
        index = _checked_index(index.reshape(-1), self.shape[dim], dim, RuntimeError)
        if index.tolist() == list(range(self.shape[dim])):
            return self[(slice(None),) * dim + (slice(None),)]
        return self[(slice(None),) * dim + (index,)]
