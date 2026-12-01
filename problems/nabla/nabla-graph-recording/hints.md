Read the `is_leaf` rule carefully. In PyTorch, a tensor with `requires_grad=False` is always a leaf, even if it was produced by an operation on other non-grad tensors. Only a tensor that both requires gradients and has a `grad_fn` is non-leaf.

---

When `_make_edge(t)` meets a leaf tensor that requires gradients, check whether `t._grad_accumulator` already holds an `AccumulateGrad` instance before creating one. Storing the sink on the leaf itself guarantees that every edge targeting `t` points to the same node object, without turning `t.grad_fn` into a non-`None` value.

---

Both `AddBackward` and `MulBackward` must emit one `Edge` and one `InputMetadata` per forward operand, in order `(a, b)`, even when one operand has `requires_grad=False`. Keeping `Edge(None, 0)` in its slot preserves positional alignment between `next_edges`, `input_metadata`, and the tuple returned by `apply` in the next lesson.

---

Check the recording guard in `__add__` and `__mul__`: a backward node is created only when `_grad_enabled` is true AND at least one operand has `requires_grad=True`. Also ensure `MulBackward.__init__` saves `(a, b)` in that exact order, and `Tensor.__init__` rejects non-floating-point dtypes with `RuntimeError` whenever `requires_grad` becomes true (including when `grad_fn` is provided).
