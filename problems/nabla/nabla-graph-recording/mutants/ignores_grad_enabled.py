# BUG: __add__ and __mul__ ignore _grad_enabled and still record graph nodes when grad is disabled.
# ruff: noqa: F821
class Tensor:
    def __add__(self, other):
        other = _ensure_tensor(other, self)
        out_data = self.data + other.data
        if self.requires_grad or other.requires_grad:
            node = AddBackward(self, other)
            return Tensor(out_data, requires_grad=True, grad_fn=node)
        return Tensor(out_data, requires_grad=False)

    def __mul__(self, other):
        other = _ensure_tensor(other, self)
        out_data = self.data * other.data
        if self.requires_grad or other.requires_grad:
            node = MulBackward(self, other)
            return Tensor(out_data, requires_grad=True, grad_fn=node)
        return Tensor(out_data, requires_grad=False)
