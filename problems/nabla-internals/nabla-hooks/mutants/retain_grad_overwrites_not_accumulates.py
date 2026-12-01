# BUG: retain_grad overwrites self.grad instead of accumulating across backward passes.
# ruff: noqa: F821


class Tensor:
    def retain_grad(self):
        if not self.requires_grad:
            raise RuntimeError("can't retain_grad on Tensor that has requires_grad=False")
        if self.is_leaf or self._retains_grad:
            return
        self._retains_grad = True

        def _retain(grad):
            if _grad_enabled:
                self.grad = grad
            else:
                self.grad = Tensor(grad.data.clone(), requires_grad=False)

        _retain._is_retain_grad = True
        self.register_hook(_retain)
