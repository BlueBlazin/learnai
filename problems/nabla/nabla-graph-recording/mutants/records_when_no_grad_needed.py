# BUG: __add__ always records an AddBackward node even when neither operand requires grad.
# ruff: noqa: F821
class Tensor:
    def __add__(self, other):
        other = _ensure_tensor(other, self)
        out_data = self.data + other.data
        if _grad_enabled:
            node = AddBackward(self, other)
            return Tensor(out_data, requires_grad=True, grad_fn=node)
        return Tensor(out_data, requires_grad=False)
