# BUG: Tensor.sum treats an empty tuple dim=() as reducing zero axes instead of all axes.
# ruff: noqa: F821


class Tensor:
    def sum(self, dim=None, keepdim=False):
        if dim == ():
            return self.reshape(self.shape)
        if dim is None and not keepdim:
            out_data = self.data.sum()
        else:
            out_data = self.data.sum(dim=dim, keepdim=keepdim)
        if _grad_enabled and self.requires_grad:
            dims = _normalize_reduce_dims(dim, self.ndim)
            return Tensor(
                out_data,
                requires_grad=True,
                grad_fn=SumBackward(self, dims, keepdim),
            )
        return Tensor(out_data, requires_grad=False)
