# BUG: mean divides the sum by the number of elements of the whole tensor instead of the number folded into each result element, so it is right only when every axis is reduced.
# ruff: noqa: F821
class Tensor:
    def mean(self, dim=_NO_DIM, keepdim=_NO_DIM):
        if not self.dtype.is_floating_point:
            raise NotImplementedError(
                "mean(): could not infer output dtype. Input dtype must be either a floating "
                f"point or complex dtype. Got: {self.dtype.name}"
            )
        return self.sum(dim, keepdim) / self.numel()
