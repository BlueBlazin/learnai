# BUG: mT swaps axes 0 and 1 instead of the last two, which is the same thing only for a matrix.
class Tensor:
    @property
    def mT(self):
        if self.ndim == 0:
            return self
        if self.ndim == 1:
            raise RuntimeError(
                "tensor.mT is only supported on matrices or batches of matrices. "
                f"Got {self.ndim}-D tensor."
            )
        return self.transpose(0, 1)
