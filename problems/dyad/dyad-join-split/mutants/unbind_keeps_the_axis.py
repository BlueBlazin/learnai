# BUG: unbind returns slices of length 1 and keeps the axis, so each piece has one axis too many.
# ruff: noqa: F821
class Tensor:
    def unbind(self, dim=0):
        if self.ndim == 0:
            raise IndexError("Dimension specified as 0 but tensor has no dimensions")
        dim = _normalize_dim(dim, self.ndim)
        return tuple(self[(slice(None),) * dim + (slice(i, i + 1),)] for i in range(self.shape[dim]))
