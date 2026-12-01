# BUG: calling retain_grad() twice on a non-leaf registers two hooks and doubles self.grad.
# ruff: noqa: F821


class Tensor:
    def retain_grad(self):
        if not self.requires_grad:
            raise RuntimeError("can't retain_grad on Tensor that has requires_grad=False")
        if self.is_leaf:
            return
        self._retains_grad = True

        def _retain(grad):
            if _grad_enabled:
                self.grad = grad if self.grad is None else self.grad + grad
            else:
                if self.grad is None:
                    self.grad = Tensor(grad.data.clone(), requires_grad=False)
                else:
                    self.grad.data.add_(grad.data)

        _retain._is_retain_grad = True
        self.register_hook(_retain)
