# BUG: CustomFunctionNode.apply omits sum_to_size un-broadcasting on returned gradients.
# ruff: noqa: F821


class CustomFunctionNode(Node):
    def apply(self, *grad_outputs):
        grads = self._fn_cls.backward(self._ctx, *grad_outputs)
        if not isinstance(grads, tuple):
            grads = (grads,)
        if len(grads) != len(self.next_edges):
            raise RuntimeError(
                f"{self._fn_cls.__name__}.backward returned {len(grads)} gradients, "
                f"expected {len(self.next_edges)}"
            )
        return grads
