# BUG: Tensor.requires_grad_ returns a new Tensor instead of mutating self in place and returning self.


class Tensor:
    def requires_grad_(self, requires_grad=True):
        requires_grad = bool(requires_grad)
        if not self.is_leaf and requires_grad != self.requires_grad:
            raise RuntimeError(
                "you can only change requires_grad flags of leaf variables. "
                "If you want to use a computed variable in a subgraph that doesn't require "
                "differentiation use var_no_grad = var.detach()."
            )
        if requires_grad and not self.dtype.is_floating_point:
            raise RuntimeError("only Tensors of floating point dtype can require gradients")
        return Tensor(self.data.clone(), requires_grad=requires_grad)
