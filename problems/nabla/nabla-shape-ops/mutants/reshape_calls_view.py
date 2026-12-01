# BUG: Tensor.reshape calls self.data.view instead of self.data.reshape, failing on non-contiguous inputs.
# ruff: noqa: F821


class Tensor:
    def reshape(self, *shape):
        out_data = self.data.view(*shape)
        if _grad_enabled and self.requires_grad:
            return Tensor(out_data, requires_grad=True, grad_fn=ViewBackward(self))
        return Tensor(out_data, requires_grad=False)
