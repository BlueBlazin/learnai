# BUG: mean accepts a tensor that is not floating point and returns a float32 mean, where PyTorch raises RuntimeError.
# ruff: noqa: F821
class Tensor:
    def mean(self, dim=_NO_DIM, keepdim=_NO_DIM):
        count = math.prod(self.shape[d] for d in _reduction_dims(dim, self.ndim))
        return self.sum(dim, keepdim) / count
