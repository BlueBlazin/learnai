# BUG: CustomFunctionNode.apply skips checking that backward returns one gradient per forward argument.
# ruff: noqa: F821


class CustomFunctionNode(Node):
    def apply(self, *grad_outputs):
        grads = self._fn_cls.backward(self._ctx, *grad_outputs)
        if not isinstance(grads, tuple):
            grads = (grads,)
        out = []
        for g, meta in zip(grads, self._full_metadata):
            if g is not None and meta is not None and g.shape != meta.shape:
                g = sum_to_size(g, meta.shape)
            out.append(g)
        return tuple(out)
