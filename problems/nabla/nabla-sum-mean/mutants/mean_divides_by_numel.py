# BUG: Tensor.mean divides by self.numel() instead of the product of the reduced axes.
# ruff: noqa: F821


class Tensor:
    def mean(self, dim=None, keepdim=False):
        if dim is None and not keepdim:
            out_data = self.data.mean()
        else:
            out_data = self.data.mean(dim=dim, keepdim=keepdim)
        if _grad_enabled and self.requires_grad:
            dims = _normalize_reduce_dims(dim, self.ndim)
            return Tensor(
                out_data,
                requires_grad=True,
                grad_fn=MeanBackward(self, dims, keepdim, self.numel()),
            )
        return Tensor(out_data, requires_grad=False)
