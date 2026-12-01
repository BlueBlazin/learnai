Handle the 1-D dot product `(k,) @ (k,)` as its own small branch first. What are the partial derivatives of $\sum_i a_i b_i$ with respect to `a` and `b` when the upstream gradient `grad` is a scalar?

---

For all other rank combinations, lift any 1-D operand to 2-D just as forward `matmul` does: prepend a size-1 axis to a 1-D left operand (and insert axis `-2` into `grad`), or append a size-1 axis to a 1-D right operand (and insert axis `-1` into `grad`). After multiplying, squeeze that temporary axis back off the corresponding gradient.

---

Use `.mT` rather than `.T` to transpose the matrix operands in `g_mat @ b_mat.mT` and `a_mat.mT @ g_mat`. `.mT` swaps only the last two axes, keeping all batch dimensions in order, and `sum_to_size` reduces any broadcast batch axes back to `a.shape` and `b.shape`.

---

Check `self.next_edges[0].function is not None` and `self.next_edges[1].function is not None` before computing `ga` and `gb` so non-grad operands receive `None`, and keep `a` and `b` saved via `save_for_backward` without detaching them so `apply` stays differentiable under `_grad_enabled = True`.
