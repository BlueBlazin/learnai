## The idea

Backward nodes hold references to forward inputs and outputs through `self._saved`. Keeping those references alive after a node runs wastes memory across the rest of the backward pass; dropping them silently without tracking state would cause cryptic unpacking errors (`ValueError: not enough values to unpack`) on a second backward pass.

Three coordinated pieces implement PyTorch's graph-lifetime contract:

1. **`Node.release_variables()`** resets `self._saved = ()` (breaking strong references immediately) and sets `self._freed = True`.
2. **`Node.saved_tensors`** checks `if self._freed:` first and raises PyTorch's descriptive `RuntimeError` before unpacking `self._saved`.
3. **`Engine._run_ready_queue`** calls `node.release_variables()` right after `grads_out = node.apply(*slots)` whenever `not retain_graph`.

Because `AccumulateGrad` handles leaf accumulation and continues before reaching the `node.apply(*slots)` / `release_variables()` path, leaf accumulators stay reusable across fresh forward passes. Because stateless nodes (`AddBackward`, `SubBackward`, `NegBackward`, `SumBackward`) never read `self.saved_tensors`, they still run cleanly on a second `backward()` call without `retain_graph=True`.

## Reference solution (Python)

```python
class Node:
    @property
    def saved_tensors(self):
        if self._freed:
            raise RuntimeError(
                "Trying to backward through the graph a second time "
                "(or directly access saved tensors after they have already been freed). "
                "Specify retain_graph=True if you need to backward through the graph a second time."
            )
        out = []
        for t, version in self._saved:
            out.append(t)
        return tuple(out)

    def release_variables(self):
        self._saved = ()
        self._freed = True
```

Inside `Engine._run_ready_queue`, directly after calling `node.apply(*slots)`:

```python
grads_out = node.apply(*slots)
if not retain_graph and hasattr(node, "release_variables"):
    node.release_variables()
```

## Common mistakes

- **Making `release_variables` a no-op** (`release_variables_noop`): saved tensors are never cleared, leaking memory and silently allowing a second `backward()` on stateful graphs.
- **Forgetting to call `release_variables` in `Engine._run_ready_queue`** (`engine_forgets_release`): `Node.release_variables` works in isolation, but `backward()` never frees the graph.
- **Ignoring `retain_graph=True`** (`ignores_retain_graph_true`): calling `release_variables()` unconditionally breaks multi-loss shared subgraphs and `retain_graph=True` passes.
- **Returning `()` from `saved_tensors` after release** (`saved_tensors_returns_empty_when_freed`): triggers a cryptic `ValueError` during tuple unpacking inside `MulBackward.apply` instead of raising `RuntimeError`.
- **Setting `_freed = True` without clearing `_saved`** (`release_keeps_saved_refs`): raises on a second backward but still pins every saved tensor in memory.
- **Blocking `_freed` nodes in the engine loop** (`blocks_stateless_second_backward`): rejects a second `backward()` on stateless graphs like `(x + 1.0).sum()`, diverging from PyTorch 2.15.
- **Releasing variables before `node.apply(*slots)`** (`releases_before_apply`): crashes even the very first `backward()` pass because the node can no longer read its own saved tensors.
- **Importing a forbidden library** (`uses_torch`): violates the pure-`dyad` constraint.

## Complexity

`release_variables()` runs in $O(1)$ time per node ($O(V)$ total across a backward pass) and reduces peak activation memory by dropping each node's saved tensors immediately after its `apply` finishes.

## In the wild

PyTorch 2.15 defines the base virtual hook in `torch/csrc/autograd/node.h`:

- **`Node::release_variables()`** (`virtual void release_variables() {}`) and `Node::will_release_variables()`.
- **`torch/csrc/autograd/graph_task.h`**: `GraphTask::keep_graph_` stores the `retain_graph` flag read by `Engine::evaluate_function`.
- **`torch/csrc/autograd/generated/Functions.h`**: code-generated backward nodes override `release_variables()` only for their saved fields. For example, `MulBackward0::release_variables()` calls `other_.reset_data(); self_.reset_data();` on its two `SavedVariable` members, whereas `AddBackward0::release_variables()` has an empty body because addition saves no tensors.
- **`torch/csrc/autograd/saved_variable.h`**: `SavedVariable::reset_data()` clears the underlying tensor while leaving a `was_default_constructed_` / freed marker so a later `SavedVariable::unpack()` raises the exact `"Trying to backward through the graph a second time..."` `RuntimeError`.

**The same.** Both engines free saved variables per node immediately after `apply` unless `retain_graph=True`, raise `RuntimeError` when a freed saved tensor is unpacked, and allow a second backward through stateless nodes like `AddBackward`.

**Different.** PyTorch tracks freed state per `SavedVariable` (and supports `saved_tensors_hooks` for offloading activations to CPU or recomputing them), whereas `nabla` tracks a single `_freed` flag per `Node` and clears the `_saved` tuple directly.
