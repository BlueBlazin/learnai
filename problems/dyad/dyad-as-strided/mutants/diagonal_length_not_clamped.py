# BUG: the length is min(n1, n2) whatever the offset, so a shifted diagonal runs past the edge.
# ruff: noqa: F821
class Tensor:
    def diagonal(self, offset=0, dim1=0, dim2=1):
        dim1, dim2 = _normalize_dim(dim1, self.ndim), _normalize_dim(dim2, self.ndim)
        if dim1 == dim2:
            raise RuntimeError(f"diagonal dimensions cannot be identical {dim1}, {dim2}")
        rows, columns = self.shape[dim1], self.shape[dim2]
        start = self._offset
        if offset >= 0:
            length = min(rows, columns)
            start += offset * self._strides[dim2] if length else 0
        else:
            length = min(rows, columns)
            start -= offset * self._strides[dim1] if length else 0
        rest = [d for d in range(self.ndim) if d not in (dim1, dim2)]
        return self.as_strided(
            [self.shape[d] for d in rest] + [length],
            [self._strides[d] for d in rest] + [self._strides[dim1] + self._strides[dim2]],
            start,
        )
