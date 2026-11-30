# BUG: chunk cuts pieces of size n // chunks and not ceil(n / chunks), so an axis of 7 cut into 3 gives four pieces of 2, 2, 2, 1 where PyTorch gives 3, 3, 1.
# ruff: noqa: F821
class Tensor:
    def chunk(self, chunks, dim=0):
        if not _is_int(chunks):
            raise TypeError(
                f"chunk(): argument 'chunks' must be int, not {type(chunks).__name__}"
            )
        chunks = operator.index(chunks)
        if self.ndim == 0:
            raise RuntimeError("chunk expects at least a 1-dimensional tensor")
        if chunks <= 0:
            raise RuntimeError(f"chunk expects `chunks` to be greater than 0, got: {chunks}")
        length = self.shape[_normalize_dim(dim, self.ndim)]
        if length == 0:
            return self.split([0] * chunks, dim)
        return self.split(max(length // chunks, 1), dim)
