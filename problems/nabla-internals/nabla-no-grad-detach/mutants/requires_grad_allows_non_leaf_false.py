# BUG: Tensor.requires_grad_(False) allows mutating a non-leaf tensor instead of raising RuntimeError.


class Tensor:
    def requires_grad_(self, requires_grad=True):
        requires_grad = bool(requires_grad)
        if requires_grad == self.requires_grad:
            return self
        if requires_grad and not self.dtype.is_floating_point:
            raise RuntimeError("only Tensors of floating point dtype can require gradients")
        self.requires_grad = requires_grad
        return self
