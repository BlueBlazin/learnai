Start with `sum_to_size(t, shape)` by right-aligning `shape` against `t.shape`: how many leading axes of `t` are absent from `shape`, and among the remaining aligned axes, which ones were broadcast from size `1`? Check that every other aligned axis matches exactly (raising `RuntimeError` otherwise), sum all reduced axes in one call with `keepdim=True`, and reshape to drop leading axes only when the rank changed.

---

For `SumToSizeBackward`, think about the dual of summing along broadcast axes: each reduced position contributed equally to every element it was summed from, so the backward pass broadcasts `grad` back to `self.input_shape`. Because `Tensor.expand` does not exist yet, adding `zeros(self.input_shape, dtype=grad.dtype, device=grad.device)` performs that broadcast using an existing differentiable `nabla` operation, so second-order graphs stay intact.

---

Wire un-broadcasting once inside `Engine._run_topo`: right where the `# nabla-broadcast-arith` `raise NotImplementedError` placeholder sits, reduce `g_in` with `sum_to_size(g_in, expected)` whenever `g_in.shape != expected`. Because `_run_topo` runs with `_grad_enabled = False`, `sum_to_size` executes the forward reduction cleanly without building extra backward nodes.

---

For `NegBackward`, `SubBackward`, and `DivBackward`, write every formula with `nabla` tensor operations rather than `.data` arithmetic so calling `apply` with `_grad_enabled = True` preserves `grad_fn`. Check `self.next_edges[i].function is not None` in binary nodes (`SubBackward` and `DivBackward`) so non-differentiable operands receive `None`, and verify the denominator derivative of `a / b`: $-\text{grad} \cdot a / b^2 = -\text{grad} \cdot (a / b) / b$.
