# BUG: Tensor.max(dim) splits ties evenly like amax instead of routing all gradient to the single argmax index.
# ruff: noqa: F821


class Tensor:
    def max(self, dim=None, keepdim=False):
        if dim is None:
            return self.amax()
        res = self.data.max(dim=dim, keepdim=keepdim)
        dims = _normalize_reduce_dims(dim, self.ndim)
        indices = Tensor(res.indices, requires_grad=False)
        if _grad_enabled and self.requires_grad:
            node = AmaxBackward(self, dims, keepdim)
            values = Tensor(res.values, requires_grad=True, grad_fn=node)
            node.save_for_backward(self, values)
        else:
            values = Tensor(res.values, requires_grad=False)
        return dd.MaxResult(values, indices)
