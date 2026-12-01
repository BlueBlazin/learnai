Keep the responsibility split clean: `release_variables()` is only responsible for clearing `self._saved` and flagging `self._freed = True`, while `saved_tensors` is the single place that raises `RuntimeError` when `self._freed` is true.

---

Why must the `_freed` check live in `Node.saved_tensors` instead of in `Engine._run_ready_queue`? Think about what happens on a second `y.backward()` for `y = (x + 5.0).sum()`: `AddBackward` saves no tensors and never reads `self.saved_tensors`, so checking `_freed` in the engine would reject a stateless graph that PyTorch 2.15 allows.

---

In `Engine._run_ready_queue`, check where `node.release_variables()` should be called: it must run *after* `grads_out = node.apply(*slots)` (so the node can read its own saved tensors during `apply`), *inside* the `while ready:` loop (so saved tensors are freed eagerly before upstream nodes run), *only* when `not retain_graph`, and *never* on `AccumulateGrad` sinks (which already return early before `node.apply(*slots)`).
