Start with the version counter on `Node`. Every `dyad.Tensor` already exposes `t.data._version`, which increments automatically whenever its underlying `dyad.Storage` is mutated in place (through any view or detached tensor). Pair each saved `Tensor` with its version integer in `save_for_backward`, and verify every pair in `saved_tensors` right after the existing `_freed` check.

---

For `_check_inplace(t)`, only one combination is forbidden: gradient recording is currently enabled, `t` is a leaf, and `t.requires_grad` is true. When `no_grad()` is active or `t` is a non-leaf (or does not require grad), `_check_inplace` allows the mutation to proceed.

---

When a non-leaf tensor is mutated in place while gradients are tracked, you must mutate `self.data` in place, replace `self.grad_fn` with the new backward node whose `next_edges` link to the *previous* `self.grad_fn` (and to the second operand if any), reset `self.output_nr = 0`, set `self.requires_grad = True`, and return `self`. Remember that `FillBackward` blocks gradient to the overwritten tensor by returning zeros (not `None`), while `CopyBackward` zeros the overwritten destination's gradient and forwards `grad` unchanged to `src`.

---

Look carefully at `Tensor.mul_`: `MulBackward` saves both operands so it can compute `grad * other` and `grad * old_self`. If you mutate `self.data` first, `self` no longer holds its pre-mutation values and self-aliasing `y.mul_(y)` would save `other` at the post-mutation version instead of version `0`. Clone a detached snapshot of `self.data`, capture `_make_edge(self)` and `self`'s `InputMetadata`, and construct `MulBackward(snapshot, other_t)` (with `next_edges` and `input_metadata` wired to the old edge) *before* calling `self.data.mul_(other_t.data)`.
