# BUG: chunk returns exactly `chunks` pieces of nearly equal sizes, as 2, 2, 1, 1, 1 for 7 elements in 5 pieces, where PyTorch fixes the size at ceil(n / chunks) and returns fewer pieces.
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
        base, extra = divmod(length, chunks)
        sizes = [base + (1 if i < extra else 0) for i in range(chunks) if base or i < extra]
        return self.split(sizes, dim)
