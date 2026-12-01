## The idea

Every tensor that participates in autograd corresponds to one `(node, input_nr)` pair returned by `_make_edge(t)`: `(t._grad_accumulator, 0)` for a leaf, and `(t.grad_fn, t.output_nr)` for a non-leaf. Storing hook lists in `node._hooks[input_nr]` unifies leaf hooks, non-leaf hooks, and multi-output nodes (such as `split` or `unbind`) in a single dictionary lookup inside `Engine._run_ready_queue`.

When a node is popped from `ReadyQueue` and its `InputBuffer` is finalized into `slots`, running `_apply_hooks` before `target_map` capture, `AccumulateGrad.apply`, and `node.apply` guarantees that a replacement gradient is seen everywhere downstream: by subsequent hooks, by `nabla.grad`, by `leaf.grad`, and by all ancestor nodes. Running user hooks in FIFO registration order and `retain_grad` hooks after them ensures that `y.grad` always captures the final post-hook gradient, even if `retain_grad()` was registered before a user hook.

## Reference solution (Python)

```python
class HookHandle:
    def __init__(self, hook_list, hook):
        self._hook_list = hook_list
        self.hook = hook

    def remove(self):
        if self in self._hook_list:
            self._hook_list.remove(self)


def _apply_hooks(handles, grad):
    snapshot = list(handles)
    ordered = [h for h in snapshot if not getattr(h.hook, "_is_retain_grad", False)] + [
        h for h in snapshot if getattr(h.hook, "_is_retain_grad", False)
    ]
    for handle in ordered:
        updated = handle.hook(grad)
        if updated is not None:
            if not isinstance(updated, Tensor):
                raise TypeError(
                    f"backward hook must return Tensor or None, got {type(updated).__name__}"
                )
            if updated.shape != grad.shape:
                raise RuntimeError(
                    f"backward hook returned Tensor with shape {list(updated.shape)}, "
                    f"expected {list(grad.shape)}"
                )
            if updated.dtype != grad.dtype:
                raise RuntimeError(
                    f"backward hook returned Tensor with dtype {updated.dtype.name}, "
                    f"expected {grad.dtype.name}"
                )
            grad = updated
    return grad
```

On `Tensor`:

```python
    def register_hook(self, hook):
        if not self.requires_grad:
            raise RuntimeError("cannot register a hook on a tensor that doesn't require gradient")
        edge = _make_edge(self)
        hook_list = edge.function._hooks.setdefault(edge.input_nr, [])
        handle = HookHandle(hook_list, hook)
        hook_list.append(handle)
        return handle

    def retain_grad(self):
        if not self.requires_grad:
            raise RuntimeError("can't retain_grad on Tensor that has requires_grad=False")
        if self.is_leaf or self._retains_grad:
            return
        self._retains_grad = True

        def _retain(grad):
            if _grad_enabled:
                self.grad = grad if self.grad is None else self.grad + grad
            else:
                if self.grad is None:
                    self.grad = Tensor(grad.data.clone(), requires_grad=False)
                else:
                    self.grad.data.add_(grad.data)

        _retain._is_retain_grad = True
        self.register_hook(_retain)
```

And inside `Engine._run_ready_queue`, replacing the `# nabla-hooks` stub line with `slots[slot_idx] = _apply_hooks(handles, slots[slot_idx])` runs the hooks before target capture and node execution.

## Common mistakes

- **Allowing `register_hook` on a non-grad tensor** (`register_allows_no_grad`): `_make_edge(self)` returns `Edge(None, 0)`, crashing or silently attaching nowhere instead of raising `RuntimeError`.
- **Discarding non-`None` return values in `_apply_hooks`** (`apply_hooks_ignores_return`): observer hooks appear to work, but replacement hooks fail to modify downstream gradients.
- **Running hooks in reverse order** (`apply_hooks_reverse_order`): non-commuting hooks (for example scale then add, or replace then log) produce the wrong result.
- **Skipping shape or dtype validation on returned gradients** (`apply_hooks_skips_shape_check`, `apply_hooks_skips_dtype_check`): silently feeds a wrong-shaped or wrong-dtype tensor into `node.apply` instead of raising `RuntimeError`.
- **Making `HookHandle.remove()` a no-op** (`handle_remove_noop`): removed hooks continue firing on later backward passes.
- **Running `retain_grad` before user hooks registered later** (`retain_grad_before_user_hooks`): `y.retain_grad(); y.register_hook(...)` records the pre-hook gradient in `y.grad` instead of the modified gradient.
- **Overwriting `self.grad` in `retain_grad` instead of accumulating** (`retain_grad_overwrites_not_accumulates`): loses earlier gradients when backward runs twice with `retain_graph=True`.
- **Forgetting the `_retains_grad` idempotency guard** (`retain_grad_double_registers`): calling `retain_grad()` twice registers two hooks and doubles `y.grad`.
- **Importing a forbidden library** (`uses_torch`): violates the pure-`dyad` constraint.

## Complexity

Registering and removing a hook take $O(1)$ and $O(k)$ time respectively for $k$ hooks on a slot. During backward, `_apply_hooks` visits each registered handle once in $O(k)$ time and adds zero overhead to nodes with empty `_hooks`.

## In the wild

PyTorch 2.15 implements this exact ordering split in C++ and Python:

- **`torch/csrc/autograd/node.h`**: every `Node` holds separate hook containers (`pre_hooks_`, `tensor_pre_hooks_`, `retains_grad_hooks_`, and `post_hooks_`). As documented in `NOTE [Hooks ordering]` on `Node`, `tensor_pre_hooks_` execute whenever the engine traverses a node even if the node is not executed, and `retains_grad_hooks_` are keyed by `output_idx` and always ordered after all other `tensor_pre_hooks_`.
- **`torch/_tensor.py`** (`Tensor.register_hook`) and **`torch/utils/hooks.py`** (`RemovableHandle`): PyTorch stores user hooks in an `OrderedDict` on `self._backward_hooks`, registers the dict onto `self.grad_fn`, and returns a `RemovableHandle` (which also implements `__enter__`/`__exit__` for `with`-block scoping and holds a weak reference to the hook dict so a live handle cannot leak the graph).
