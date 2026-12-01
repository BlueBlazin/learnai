# BUG: CustomFunctionNode.apply forgets to wrap a bare Tensor return from backward into a 1-tuple.
# ruff: noqa: F821


class CustomFunctionNode(Node):
    def apply(self, *grad_outputs):
        grads = self._fn_cls.backward(self._ctx, *grad_outputs)
        if len(grads) != len(self.next_edges):
            raise RuntimeError(
                f"{self._fn_cls.__name__}.backward returned {len(grads)} gradients, "
                f"expected {len(self.next_edges)}"
            )
        out = []
        for g, meta in zip(grads, self._full_metadata):
            if g is not None and meta is not None and g.shape != meta.shape:
                g = sum_to_size(g, meta.shape)
            out.append(g)
        return tuple(out)
