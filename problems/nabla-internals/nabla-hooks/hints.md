Start with `HookHandle` and `Tensor.register_hook`. A `HookHandle` only needs to remember the list that holds it and the user's callable, and `remove()` removes `self` from that list only if it is still present. In `register_hook`, reject tensors that do not require grad with `RuntimeError`, then use `_make_edge(self)` so both leaf tensors (`AccumulateGrad`, slot 0) and non-leaf tensors (`grad_fn`, `output_nr`) store their handle list at `edge.function._hooks[edge.input_nr]`.

---

Next, wire `_apply_hooks(handles, grad)` into `Engine._run_ready_queue` at the `# nabla-hooks` stub line. Snapshot the handle list before iterating so self-removing hooks cannot skip neighbors. For each handle, if it returns a non-`None` value, check `isinstance(..., Tensor)` (`TypeError`), matching `shape` (`RuntimeError`), and matching `dtype` (`RuntimeError`) before replacing `grad`.

---

For `Tensor.retain_grad()`, guard on `requires_grad` (`RuntimeError`), return early on leaf tensors or when `self._retains_grad` is already `True`, set `self._retains_grad = True`, and register a closure via `self.register_hook(...)`. Inside the closure, mirror `AccumulateGrad.apply`: accumulate out of place when `_grad_enabled` is true so `create_graph=True` preserves the graph on `self.grad`, and clone or add in place on `.data` when `_grad_enabled` is false.

---

To match PyTorch 2.15 when `retain_grad()` is called before `register_hook()`, partition the snapshot inside `_apply_hooks` into two passes: run all user hooks in registration order first, and run any `retain_grad` hooks second. You can mark the closure created by `retain_grad()` (or distinguish it on the handle) so `_apply_hooks` always runs it after user hooks while preserving registration order within each group.
