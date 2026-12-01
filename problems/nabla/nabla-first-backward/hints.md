In `Tensor.backward`, check all error conditions before touching the engine: `self.requires_grad` must be true; when `gradient` is omitted, `self.numel()` must equal `1` (not `self.ndim == 0`, because a shape `(1, 1)` tensor is also a single element); when `gradient` is supplied, check its type (`Tensor`) and shape (`gradient.shape == self.shape`).

---

For `MulBackward.apply(grad)`, remember the product rule: the derivative of $a \cdot b$ with respect to $a$ is $b$, and with respect to $b$ is $a$. Guard each side with `self.next_edges[i].function is not None` so a non-differentiable operand returns `None` instead of doing unnecessary work.

---

Inside `Engine._run_chain`, disable the module-level `_grad_enabled` flag before starting the walk and restore it in a `finally` block. Without disabling it, the `nabla` multiplication inside `MulBackward.apply` records a new backward graph during the backward pass, and leaf `.grad` tensors end up tracking gradients.

---

In `AccumulateGrad.apply(grad)`, be careful of two things: first, do not overwrite an existing `self.variable.grad` (add into it so multiple backward passes accumulate); second, clone `grad.data` when initializing `self.variable.grad` so a later in-place addition does not mutate a `gradient` seed tensor owned by the caller.
