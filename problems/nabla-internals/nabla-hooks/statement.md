After this lesson your engine supports backward tensor hooks (`Tensor.register_hook` returning a removable `HookHandle`) and non-leaf gradient retention (`Tensor.retain_grad`) built directly on the hook mechanism. This is the first lesson of the hooks and forward mode group.

## What is already in your file

Your file already defines:

- `Node.__init__`, which initializes `self._hooks = {}` on every backward node (including `AccumulateGrad`).
- `Tensor.__init__`, which initializes `self._retains_grad = False`.
- `_make_edge(t)`, which returns `Edge(t._grad_accumulator, 0)` for a leaf tensor requiring gradients (creating and caching `AccumulateGrad(t)` on demand) and `Edge(t.grad_fn, t.output_nr)` for a non-leaf tensor.
- `Engine._run_ready_queue`, which already loops over `node._hooks` right after `slots = list(buf.to_tuple())` and before `target_map` capture, `AccumulateGrad.apply`, and `node.apply(*slots)`.

Search the file for `# ---- nabla-hooks ----`: your new stubs `HookHandle` and `_apply_hooks` sit after `_make_edge`, and `Tensor.register_hook` and `Tensor.retain_grad` sit at the end of `Tensor`. You also replace the single `# nabla-hooks` stub line inside `Engine._run_ready_queue`.

## Mental model

During a backward pass, a tensor's gradient is complete at exactly one point: when the node producing that tensor (its `grad_fn` for a non-leaf, or its cached `AccumulateGrad` sink for a leaf) is popped from `ReadyQueue` and its `InputBuffer` is converted into `slots`.

1. **Where hooks live.** A hook registered on tensor `t` is attached to `(edge.function, edge.input_nr)` where `edge = _make_edge(t)`. Keying `node._hooks` by `input_nr` keeps hooks on different outputs of a multi-output node (such as `split` or `unbind`) completely separate, and using `_make_edge(t)` handles leaves and non-leaves through one uniform path.
2. **Observation and replacement.** Each hook is called as `hook(grad)`. Returning `None` leaves `grad` untouched (pure observation, such as logging or saving). Returning a `Tensor` replaces `grad` for every subsequent hook, for `nabla.grad` target capture, for `AccumulateGrad`, and for `node.apply(*slots)`. Replacing with a non-`Tensor` raises `TypeError`; replacing with a different shape or dtype raises `RuntimeError`.
3. **Why `retain_grad` is a hook that runs after user hooks.** Normally, intermediate (non-leaf) tensors never populate `.grad` so their gradient buffers can be freed immediately. Calling `y.retain_grad()` registers a hook on `y` that accumulates the incoming gradient into `y.grad` (out of place when `_grad_enabled` is true for `create_graph=True`, detached clone / in-place add when false). To match PyTorch 2.15, user hooks registered with `register_hook` always run first in registration order, and `retain_grad` hooks run after them so `y.grad` records the final post-hook gradient regardless of whether `retain_grad()` was called before or after `register_hook()`.

![Gradient flow through user hooks and retain_grad hooks before capture and node.apply.](assets/hook-dispatch.svg)

> [!CHECK Suppose `x = tensor([2.0, 3.0], requires_grad=True)` and `y = x * 2.0`. You call `y.retain_grad()` first, then `y.register_hook(lambda g: g * 10.0)`, and then `(y ** 2).sum().backward()`. Predict `y.grad` and `x.grad`.]
> Before any hooks run, the gradient arriving at `y` is `2 * y = [8.0, 12.0]`. User hooks run before `retain_grad` hooks even though `retain_grad()` was called first, so the scaling hook multiplies the gradient to `[80.0, 120.0]`. The `retain_grad` hook then records `y.grad = [80.0, 120.0]`, and `MulBackward` propagates `2 * [80.0, 120.0]` to give `x.grad = [160.0, 240.0]`.

## Specification

Write `HookHandle`, `_apply_hooks`, `Tensor.register_hook`, `Tensor.retain_grad`, and replace the `# nabla-hooks` stub line in `Engine._run_ready_queue`.

```python
class HookHandle:
    def __init__(self, hook_list, hook): ...
    def remove(self): ...

def _apply_hooks(handles, grad): ...

class Tensor:
    def register_hook(self, hook): ...
    def retain_grad(self): ...
```

### `HookHandle`

- Stores a reference to the owning `hook_list` and the callable `hook` (kept on `self.hook`).
- `remove()` unregisters this handle from `hook_list` if present. Calling `remove()` more than once is a no-op and never raises.

### `_apply_hooks(handles, grad)`

- Cross-lesson helper called by `Engine._run_ready_queue` as `slots[slot_idx] = _apply_hooks(handles, slots[slot_idx])` for each non-empty handle list whose slot gradient is not `None`.
- Snapshots `handles` before iterating so a hook that removes itself or another handle during execution does not skip remaining hooks or mutate the iterated list.
- Runs user hooks first in registration order, followed by `retain_grad` hooks.
- For each handle, invokes `handle.hook(grad)`:
  - If the return value is `None`, keeps `grad` unchanged.
  - If the return value is not a `Tensor`, raises `TypeError`.
  - If the return value's `shape` does not equal `grad.shape` or its `dtype` does not equal `grad.dtype`, raises `RuntimeError`.
  - Otherwise updates `grad` to the returned `Tensor`.
- Returns the final `grad`.

### `Tensor.register_hook(self, hook)`

- If `self.requires_grad` is `False`, raises `RuntimeError`.
- Resolves `edge = _make_edge(self)`, appends a new `HookHandle(hook_list, hook)` to `edge.function._hooks.setdefault(edge.input_nr, [])`, and returns the handle.
- Works identically on leaf tensors (via `AccumulateGrad` at slot 0) and non-leaf tensors (via `grad_fn` at `output_nr`).

### `Tensor.retain_grad(self)`

- If `self.requires_grad` is `False`, raises `RuntimeError`.
- If `self.is_leaf` is `True` or `self._retains_grad` is already `True`, returns immediately without registering a hook (so repeated calls are idempotent and leaf tensors are unaffected).
- Sets `self._retains_grad = True` and registers a backward hook via `self.register_hook(...)` that accumulates the incoming gradient into `self.grad` and returns `None`:
  - When `_grad_enabled` is `True` (during `create_graph=True`), accumulates differentiably out of place (`self.grad = grad` if `None`, else `self.grad + grad`).
  - When `_grad_enabled` is `False`, stores a detached clone on first write (`Tensor(grad.data.clone(), requires_grad=False)`) and adds in place (`self.grad.data.add_(grad.data)`) on subsequent writes.

## Verification table

Confirm your implementation matches these float64 outcomes (verified against PyTorch 2.15):

| scenario | expected result |
|---|---|
| `x = [1.0, 2.0]`; `y = x * 3.0`; hook 1 logs `g` and returns `g * 10.0`; hook 2 logs `g` and returns `None`; `y.sum().backward()` | hook 1 sees `[1.0, 1.0]`, hook 2 sees `[10.0, 10.0]`, `x.grad == [30.0, 30.0]` |
| `u = [2.0, 3.0]`; `v = u * 2.0`; `v.retain_grad()`; `v.register_hook(lambda g: g * 10.0)`; `(v ** 2).sum().backward()` | `v.grad == [80.0, 120.0]`, `u.grad == [160.0, 240.0]` |
| `a = [1.0, 2.0]`; `h = a.register_hook(lambda g: g * 10.0)`; backward, then `h.remove(); h.remove(); a.grad = None`, backward on `(a * 3.0).sum()` | 1st pass `a.grad == [30.0, 30.0]`; 2nd pass `a.grad == [3.0, 3.0]` |
| `x = [1.0, 2.0, 3.0, 4.0]`; `a, b = x.split(2)`; `a.register_hook(lambda g: g * 10.0)`; `(a.sum() + b.sum()).backward()` | `x.grad == [10.0, 10.0, 1.0, 1.0]` |
| `register_hook` or `retain_grad` on `requires_grad=False`; hook returning `42`; hook returning wrong shape or wrong dtype | `RuntimeError`; `TypeError`; `RuntimeError` |

## Constraints

- Gradients are compared against PyTorch 2.15 in float64 (`rtol=1e-9, atol=1e-9`).
- A hook registered on a tensor must also fire during `nabla.grad(...)` (both on intermediate nodes and on target inputs) and stay differentiable under `create_graph=True`.
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

Backward hooks are how gradient clipping during backprop, activation-gradient inspection, distributed AllReduce overlap in DistributedDataParallel (bucket hooks fire as soon as each parameter's gradient is ready), and `retain_grad` for debugging intermediate layers all plug into the engine without changing any operation's backward formula.
