Think about how the three classes divide the work before writing code: `FunctionContext` is just a thin wrapper around the backing `CustomFunctionNode` so `save_for_backward` and `saved_tensors` live on the node itself, while arbitrary non-tensor attributes live directly on `ctx`. Build the node and context **before** calling `cls.forward` so anything saved during `forward` lands on the node automatically.

---

Consider positional argument alignment in `CustomFunctionNode`: `forward` can receive a mix of `Tensor`s and plain Python values (scalars, flags) in any order. Keep one slot per positional argument in both `next_edges` and your stored metadata tuple (using `Edge(None, 0)` and `None` for non-`Tensor` arguments), and leave the base `Node`'s `input_metadata` empty so the engine does not trip over `None` entries.

---

Trace every edge case in `CustomFunctionNode.apply`: a 1-input custom `Function` may return a bare `Tensor` or bare `None` instead of a 1-tuple, so normalize non-tuple returns first. Then verify exact arity against `len(self.next_edges)` (raising `RuntimeError` for both too few and too many gradients), and un-broadcast any tensor gradient whose shape differs from the forward input's recorded shape via `sum_to_size`.

---

Double-check the lifecycle and output-wrapping invariants in `Function.apply`: suppress global `_grad_enabled` around `cls.forward` inside a `try ... finally` block so exceptions always restore recording; update `node.num_inputs` to the actual number of outputs; attach `(requires_grad=True, grad_fn=node, output_nr=idx)` only to floating-point `Tensor` outputs when gradients are needed; and wrap all other `Tensor` outputs (including pass-through identity returns when recording is off, or `int64`/`bool` masks) as fresh non-differentiable `Tensor`s while passing non-`Tensor` outputs through unchanged.
