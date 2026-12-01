Start with `AccumulateGrad.apply` and `Tensor.backward`. In `AccumulateGrad.apply`, check `_grad_enabled`: when gradient recording is active, never detach or mutate `.grad` storage in place; instead store the incoming gradient directly on first write or add out of place so `.grad` stays in the computation graph. In `Tensor.backward`, default `retain_graph` to match `create_graph` whenever `retain_graph` is omitted, and forward both flags to `Engine.backward`.

---

For `hvp`, first verify that `x` and `v` have matching shapes (raising `RuntimeError` otherwise). Clone both inputs into fresh tensors with gradient tracking enabled on the cloned `x` and disabled on the cloned `v` so caller tensors stay untouched. Then apply Pearlmutter's reverse-over-reverse identity: compute the first-order gradient with `create_graph=True`; if that gradient does not require grad (a constant-gradient / linear function), return the detached gradient paired with a tensor of zeros; otherwise differentiate the scalar dot product of the gradient with the constant direction vector (allowing unused inputs) and return both detached tensors.

---

For `gradgradcheck`, think about what it means to check second derivatives using your existing `gradcheck`: `gradcheck` already compares analytic derivatives of a function against central finite differences of its outputs, including functions that return a tuple of tensors. Wrapping `func` into a function that returns `func`'s first-order gradients turns a second-order check into a standard first-order `gradcheck` call.

---

Watch one subtle trap in `gradgradcheck` when `inputs` has two or more `requires_grad=True` tensors: during `gradcheck`'s output probe and during `numerical_grad`'s per-input perturbation loop, `gradcheck` passes one or more of the originally differentiable inputs with `requires_grad=False`. Count how many original inputs require grad up front; whenever an incoming call has fewer differentiable arguments than that count, clone the tensor arguments restoring their original `requires_grad` flags and compute their first-order gradients without creating a graph so every gradient component is returned in order.
