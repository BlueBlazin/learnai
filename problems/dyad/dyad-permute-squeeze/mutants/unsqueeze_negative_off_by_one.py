# BUG: a negative dim in unsqueeze is wrapped against ndim, not ndim + 1, so unsqueeze(-1) puts the new axis before the last axis instead of after it.
class Tensor:
    def unsqueeze(self, dim):
        if dim < 0:
            dim += self.ndim
        if not 0 <= dim <= self.ndim:
            raise IndexError(f"Dimension out of range (got {dim})")
        stride = self.shape[dim] * self._strides[dim] if dim < self.ndim else 1
        return self._make_view(
            self.shape[:dim] + (1,) + self.shape[dim:],
            self._strides[:dim] + (stride,) + self._strides[dim:],
            self._offset,
        )
