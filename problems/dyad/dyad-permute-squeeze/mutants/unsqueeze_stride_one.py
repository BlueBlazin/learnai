# BUG: the axis that unsqueeze adds always gets stride 1; PyTorch gives it size times stride of the axis that follows.
# ruff: noqa: F821
class Tensor:
    def unsqueeze(self, dim):
        dim = _normalize_dim(dim, self.ndim + 1)
        # Any stride would do for an axis of size 1. PyTorch picks the one that keeps
        # a contiguous tensor contiguous: the span of the axis that now follows it.
        stride = 1
        return self._make_view(
            self.shape[:dim] + (1,) + self.shape[dim:],
            self._strides[:dim] + (stride,) + self._strides[dim:],
            self._offset,
        )
