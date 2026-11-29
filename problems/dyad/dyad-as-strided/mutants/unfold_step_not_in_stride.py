# BUG: the stride of the window axis is not multiplied by step, so consecutive windows start one element apart.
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
        shape[dim] = (length - size) // step + 1
        return self.as_strided(shape + [size], strides + [self._strides[dim]])
