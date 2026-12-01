# BUG: Tensor.mean computes count from only the first reduced axis dims[0] instead of the product over all dims.
# ruff: noqa: F821


class Tensor:
    def mean(self, dim=None, keepdim=False):
        if dim is None and not keepdim:
            out_data = self.data.mean()
        else:
            out_data = self.data.mean(dim=dim, keepdim=keepdim)
        if _grad_enabled and self.requires_grad:
            dims = _normalize_reduce_dims(dim, self.ndim)
            count = self.shape[dims[0]] if dims else 1
            return Tensor(
                out_data,
                requires_grad=True,
                grad_fn=MeanBackward(self, dims, keepdim, count),
            )
        return Tensor(out_data, requires_grad=False)
