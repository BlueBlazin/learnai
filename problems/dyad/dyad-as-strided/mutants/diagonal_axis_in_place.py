# BUG: the diagonal axis is put where dim1 was instead of last.
# ruff: noqa: F821
class Tensor:
    def diagonal(self, offset=0, dim1=0, dim2=1):
        dim1, dim2 = _normalize_dim(dim1, self.ndim), _normalize_dim(dim2, self.ndim)
        if dim1 == dim2:
            raise RuntimeError(f"diagonal dimensions cannot be identical {dim1}, {dim2}")
        rows, columns = self.shape[dim1], self.shape[dim2]
        start = self._offset
        if offset >= 0:
            length = max(min(rows, columns - offset), 0)
            start += offset * self._strides[dim2] if length else 0
        else:
            length = max(min(rows + offset, columns), 0)
            start -= offset * self._strides[dim1] if length else 0
        shape, strides = list(self.shape), list(self._strides)
        shape[dim1], strides[dim1] = length, self._strides[dim1] + self._strides[dim2]
        del shape[dim2], strides[dim2]
        return self.as_strided(shape, strides, start)
