# BUG: step is ignored: consecutive windows start `size` elements apart, so they never overlap and never skip.
# ruff: noqa: F821
class Tensor:
    def unfold(self, dim, size, step):
        dim = _normalize_dim(dim, self.ndim)
        length = self.shape[dim] if self.ndim else 1
        if size < 0:
            raise RuntimeError(f"size is {size} but must be >= 0")
        if size > length:
            raise RuntimeError(
                f"maximum size for tensor at dimension {dim} is {length} but size is {size}"
            )
        if step <= 0:
            raise RuntimeError(f"step is {step} but must be > 0")
        if self.ndim == 0:
            return self.as_strided((size,), (1,))
        shape, strides = list(self.shape), list(self._strides)
        shape[dim] = length // max(size, 1)
        strides[dim] = self._strides[dim] * size
        return self.as_strided(shape + [size], strides + [self._strides[dim]])
