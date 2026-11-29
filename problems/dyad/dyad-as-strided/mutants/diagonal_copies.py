# BUG: diagonal returns a new tensor holding the elements of the diagonal, not a view.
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
        rest = [d for d in range(self.ndim) if d not in (dim1, dim2)]
        view = self.as_strided(
            [self.shape[d] for d in rest] + [length],
            [self._strides[d] for d in rest] + [self._strides[dim1] + self._strides[dim2]],
            start,
        )
        return view.clone()
