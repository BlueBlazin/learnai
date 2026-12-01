# BUG: Tensor.requires_grad_(True) allows non-floating-point (int64/bool) tensors instead of raising RuntimeError.


class Tensor:
    def requires_grad_(self, requires_grad=True):
        requires_grad = bool(requires_grad)
        if requires_grad == self.requires_grad:
            return self
        if not self.is_leaf:
            raise RuntimeError(
                "you can only change requires_grad flags of leaf variables. "
                "If you want to use a computed variable in a subgraph that doesn't require "
                "differentiation use var_no_grad = var.detach()."
            )
        self.requires_grad = requires_grad
        return self
