Start with `Optimizer`. Convert `params` to a `list` inside `__init__` so callers can pass a generator without exhausting it on the first pass. `zero_grad()` simply assigns `p.grad = None` for every parameter in `self.params`, and `step()` raises `NotImplementedError`.

---

In `SGD.__init__`, reject negative `lr`, `momentum`, or `weight_decay` with `ValueError`, call `super().__init__(params)`, and store an empty dictionary keyed by parameter object for momentum buffers. In `SGD.step()`, wrap the loop in `with no_grad():`, skip any `p` whose `p.grad is None`, apply L2 weight decay by creating a new tensor (never mutating `p.grad.data`), and initialize each parameter's momentum buffer to a `.clone()` of `d_p` on its first step before updating `buf.mul_(momentum).add_(d_p)` on later steps.

---

In `Adam.__init__`, check that `lr >= 0`, both betas lie in `[0, 1)`, `eps > 0`, and `weight_decay >= 0`. In `Adam.step()`, keep a separate state dictionary entry per parameter holding its own integer `step` count and zero-initialized `m` and `v` tensors on `p.dtype` and `p.device`. Only initialize state and increment `step` when `p.grad is not None`.

---

Double-check the exact Adam update formula and mutation semantics: add coupled weight decay `p.data * weight_decay` to `g` without modifying `p.grad.data`, update `m` and `v` in place, divide `lr` by `1 - beta1**t`, compute the denominator as `(v / (1 - beta2**t)).sqrt() + eps` (with `eps` outside the square root), and finish with an in-place subtraction on `p.data` so storage identity and version counters update properly.
