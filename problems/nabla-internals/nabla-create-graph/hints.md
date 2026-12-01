Start with `AccumulateGrad.apply` and `Tensor.backward`. In `AccumulateGrad.apply`, check `_grad_enabled`: when it is true (`create_graph=True`), never detach or mutate `var.grad.data` in place; instead assign `grad` directly if `var.grad is None` or add out of place (`var.grad + grad`) so `var.grad` stays in the computation graph. In `Tensor.backward`, default `retain_graph` to `bool(create_graph)` whenever `retain_graph is None` and forward both flags to `Engine.backward`.

---

For `hvp(func, x, v)`, first validate that `x.shape == v.shape` (raising `RuntimeError` if not). Clone `x.data` into a fresh leaf with `requires_grad=True` and `v.data` into a constant tensor with `requires_grad=False` so caller tensors stay untouched. Then apply Pearlmutter's two-pass reverse-over-reverse identity: compute the first gradient `g` of `func(x_var)` with `create_graph=True`, form the scalar inner product `(g * v_const).sum()`, differentiate that scalar with respect to `x_var` via `grad`, and return `(g.detach(), hv.detach())`.

---

For `gradgradcheck`, think about what it means to check second derivatives using your existing `gradcheck`: `gradcheck` already compares analytic derivatives of a function against central finite differences of its outputs, including functions that return a tuple of tensors. Wrapping `func` into a function that returns `func`'s first-order gradients turns a second-order check into a standard first-order `gradcheck` call.

---

Watch one subtle trap in `gradgradcheck` when `inputs` has two or more `requires_grad=True` tensors: during `gradcheck`'s output probe and during `numerical_grad`'s per-input perturbation loop, `gradcheck` passes one or more of the originally differentiable inputs with `requires_grad=False`. Count `n_diff` (how many tensors in `inputs` have `requires_grad=True`) up front; whenever the incoming call has fewer than `n_diff` tensors with `requires_grad=True`, clone all tensor arguments restoring their original `requires_grad` flags from `inputs` and evaluate `grad(func(*copies), req, create_graph=False)` so every first-order gradient component is returned in order.
