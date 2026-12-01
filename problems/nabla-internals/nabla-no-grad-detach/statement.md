After this lesson you can locally disable or re-enable autograd graph recording with nested, exception-safe context managers (`no_grad`, `enable_grad`, `set_grad_enabled`), sever a tensor from the computation graph with zero memory copy (`detach`), and toggle `requires_grad` in place on leaf tensors (`requires_grad_`). This is the final lesson of the engine and lifetime group.

## What is already in your file

Your file already defines:

- Module-level `_grad_enabled` (checked by every differentiable operation before recording a `Node`).
- `Tensor` with `.data` (a `dyad.Tensor` exposing `_storage`, `_version`, `shape`, `stride()`, `storage_offset()`, `as_strided`), `.requires_grad`, `.grad_fn`, `.is_leaf`, and `.dtype.is_floating_point`.
- `contextlib` is already imported in the standard library section (or you may write your own context manager class).

Search the file for `# ---- nabla-no-grad-detach ----`: your stubs sit in two places (`Tensor.detach` and `Tensor.requires_grad_` inside `Tensor`, and `is_grad_enabled`, `set_grad_enabled`, `no_grad`, `enable_grad` near the end of the file).

## Mental model

Three distinct operations control what enters the computation graph:

1. **Dynamic scope control (`no_grad`, `enable_grad`, `set_grad_enabled`).** Every differentiable op already consults the global `_grad_enabled` flag. A context manager that toggles `_grad_enabled` must save the **previous** state on entry and restore that exact saved value in a `finally` / `__exit__` block. Saving and restoring makes arbitrary nesting work cleanly (`with no_grad(): with no_grad(): ...` stays `False` after the inner block exits; `with no_grad(): with enable_grad(): ...` restores `False` on exit) and prevents exceptions from leaving autograd permanently stuck off.
2. **Zero-copy graph cutting (`Tensor.detach`).** `detach()` returns a **new leaf `Tensor`** (`requires_grad=False`, `grad_fn=None`, `is_leaf=True`) that views the **same underlying `dyad.Storage`** (same shape, strides, offset, and storage `_version` counter) without copying any elements. Downstream operations treat the detached tensor as a constant while any in-place write through it still bumps the shared storage `_version` (which the next lesson uses to catch stale saved tensors).
3. **In-place leaf flag mutation (`Tensor.requires_grad_`).** Only leaf tensors own an independent `requires_grad` flag, and only floating-point tensors can accumulate gradients. Non-leaf tensors inherit `requires_grad=True` from their `grad_fn`, so changing a non-leaf's flag to `False` is illegal (callers must use `.detach()` instead). Asking for the flag value the tensor already has is a no-op returning `self`.

> [!CHECK Let `a = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)` and `b = a * 2.0`. Compare `a.grad` after `(a * b).sum().backward()` versus `(a * b.detach()).sum().backward()`, and predict whether mutating `b.detach().data` also changes `b.data` and `b.data._version`.]
> Without `detach()`, `a * (2a) = 2a^2` gives `a.grad = 4a = [8.0, 12.0]`. With `b.detach()`, `d = b.detach()` is treated as the constant `[4.0, 6.0]`, so gradient flows only through the left factor `a`, giving `a.grad = [4.0, 6.0]`. Because `d` shares the same `dyad.Storage` as `b`, mutating `d.data` in place modifies `b.data` directly and increments `b.data._version`.

## Specification

Write `is_grad_enabled`, `set_grad_enabled`, `no_grad`, `enable_grad`, `Tensor.detach`, and `Tensor.requires_grad_`.

```python
def is_grad_enabled(): ...
def set_grad_enabled(mode): ...
def no_grad(): ...
def enable_grad(): ...

class Tensor:
    def detach(self): ...
    def requires_grad_(self, requires_grad=True): ...
```

### Grad-mode controls

- `is_grad_enabled()` returns the current boolean value of `_grad_enabled`.
- `set_grad_enabled(mode)` returns a context manager that saves the previous `_grad_enabled`, sets `_grad_enabled = bool(mode)` on entry, and unconditionally restores the saved value on exit (including when an exception escapes the `with` block).
- `no_grad()` returns a context manager disabling gradient recording (equivalent to `set_grad_enabled(False)`).
- `enable_grad()` returns a context manager enabling gradient recording (equivalent to `set_grad_enabled(True)`).

### `Tensor.detach(self)`

- Returns a **new** `Tensor` object (`d is not self`) with `requires_grad=False`, `grad_fn=None`, and `is_leaf=True`.
- Shares the exact same underlying storage (`d.data._storage is self.data._storage`) and preserves `shape`, `stride()`, and `storage_offset()` (including on non-contiguous views), with zero data copy.
- Does not mutate `self.requires_grad` or `self.grad_fn`.

### `Tensor.requires_grad_(self, requires_grad=True)`

- Coerces `requires_grad` with `bool(requires_grad)`.
- If `requires_grad == self.requires_grad`, does nothing and returns `self` (even on non-leaf or integer/bool tensors, matching PyTorch 2.15).
- Otherwise:
  - If `not self.is_leaf`, raises `RuntimeError` explaining that `requires_grad` can only be changed on leaf variables (mentioning `"leaf"` and suggesting `.detach()`).
  - If `requires_grad` is `True` and `not self.dtype.is_floating_point`, raises `RuntimeError` explaining that only floating-point tensors can require gradients (mentioning `"floating"`).
  - Sets `self.requires_grad = requires_grad` in place and returns `self`.

## Verification table

Confirm your implementation matches these outcomes (from PyTorch 2.15 in float64):

| expression | expected result / behavior |
|---|---|
| `with no_grad(): with no_grad(): ...` (after inner exit) | `is_grad_enabled() is False` |
| `with no_grad(): with enable_grad(): z = x * 2` | `z.requires_grad is True`; after inner exit `is_grad_enabled() is False` |
| `a = [2.0, 3.0]; b = a * 2.0; (a * b.detach()).sum().backward()` | `a.grad == [4.0, 6.0]` (versus `[8.0, 12.0]` without `detach()`); `d.data._storage is b.data._storage` |
| `leaf.requires_grad_(True)` (float64 leaf, initially `False`) | returns `leaf` (`is leaf`), `leaf.requires_grad is True` |
| `(leaf * 2.0).requires_grad_(False)` | raises `RuntimeError` (`"leaf"`) |
| `(leaf * 2.0).requires_grad_(True)` | no-op, returns the same tensor |
| `nb.tensor([1, 2], dtype=dd.int64).requires_grad_(True)` | raises `RuntimeError` (`"floating"`) |

## Constraints

- Gradients and error types are compared against PyTorch 2.15 in float64 (`rtol=1e-9, atol=1e-9`).
- `detach()` must not allocate or copy storage (`d.data._storage is self.data._storage`).
- Context managers must nest arbitrarily and always restore `_grad_enabled` when an exception is raised inside the `with` block.
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

Every evaluation loop and optimizer step in PyTorch runs under `with torch.no_grad():` so forward inference and parameter updates do not build ever-growing computation graphs. Meanwhile, `detach()` is the primitive behind truncated backpropagation through time (carrying an RNN hidden state across chunks without linking graphs forever), target networks in reinforcement learning, and stop-gradient objectives in self-supervised learning.
