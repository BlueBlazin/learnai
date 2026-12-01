# BUG: Tensor.add_ mutates storage without rewiring self.grad_fn to a new AddBackward node.
# ruff: noqa: F821


class Tensor:
    def add_(self, other):
        _check_inplace(self)
        other_t = _ensure_tensor(other, self)
        self.data.add_(other_t.data)
        return self
