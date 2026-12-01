Start with `FunctionContext` and `CustomFunctionNode.__init__`. Remember that `Function.apply` passes all positional `args` (both `Tensor` and non-`Tensor` values like floats or ints) to `CustomFunctionNode`. Keep one entry per argument in `next_edges` and in your node's stored metadata tuple (`Edge(None, 0)` and `None` for non-`Tensor` args), and pass `input_metadata=()` to `super().__init__` so the engine's central un-broadcast does not expect every metadata slot to be an `InputMetadata`.

---

In `CustomFunctionNode.apply(*grad_outputs)`, call `self._fn_cls.backward(self._ctx, *grad_outputs)`. Single-argument custom functions often return a bare `Tensor` instead of a 1-tuple, so normalize any non-tuple return value into `(grads,)` before checking `len(grads) == len(self.next_edges)` (raising `RuntimeError` on mismatch). Then apply `sum_to_size(g, meta.shape)` whenever both `g` and `meta` are not `None` and their shapes differ.

---

In `Function.apply(cls, *args)`, create the `CustomFunctionNode` and `FunctionContext` before calling `cls.forward(ctx, *args)` so `ctx.save_for_backward(...)` inside `forward` writes straight onto the node. Save the current `_grad_enabled` flag, set `global _grad_enabled` to `False`, and restore it inside a `finally:` block so an exception thrown by `forward` cannot poison gradient recording for later operations.

---

After `cls.forward` returns, inspect whether `raw_out` is a `tuple` (multi-output) or a single value, and update `node.num_inputs = len(outputs)`. Wrap each `Tensor` output at index `idx` with `requires_grad=True, grad_fn=node, output_nr=idx` only when `need_grad` is true **and** `item.dtype.is_floating_point`; integer/bool `Tensor` outputs get `requires_grad=False`, and non-`Tensor` outputs pass through unchanged.
