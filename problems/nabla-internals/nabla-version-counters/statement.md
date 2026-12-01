After this lesson your engine tracks storage version counters on every saved tensor, refuses unsafe in-place writes on gradient-requiring leaves, catches stale saved tensors modified through direct ops, views, or `detach()`, and rewires the graph for valid non-leaf in-place operations (`add_`, `mul_`, `fill_`, `zero_`, `copy_`). This is the first lesson of the safety, `grad`, and higher-order group.

## What is already in your file

Your file already defines:

- `Node` (with `_saved`, `_freed`, `save_for_backward`, `saved_tensors`, `release_variables`), `InputMetadata`, `_make_edge`, `_ensure_tensor`, `_grad_enabled`, and `zeros_like`.
- `AddBackward`, `SubBackward`, `MulBackward`, and `DivBackward`.
- `dyad.Storage._version` (exposed on every `dyad.Tensor` as `t.data._version`), which `dyad` automatically increments on every in-place write to that storage, regardless of which view or detached tensor performed the write.
- Given in-place wrappers already complete in your file: `Tensor.sub_`, `Tensor.div_`, `__iadd__`, `__isub__`, `__imul__`, and `__itruediv__` (forwarding to `add_` and `mul_`).

Search the file for `# ---- nabla-version-counters ----`: your new stubs sit in two places (`Tensor.add_`, `Tensor.mul_`, `Tensor.fill_`, `Tensor.zero_`, and `Tensor.copy_` inside `Tensor`, and `_check_inplace`, `FillBackward`, `CopyBackward` near the end of the file). You also replace the `# nabla-version-counters` stub lines inside `Node.save_for_backward` and `Node.saved_tensors`.

## Mental model

In-place operations mutate a tensor's `dyad.Storage` without allocating a new buffer. They save memory, but they create two hazards for reverse-mode autodiff:

1. **Stale saved tensors (storage version counters).** Many backward nodes save an input or output tensor during forward (`ExpBackward` saves its output `y`; `MulBackward` saves both operands). If an in-place op later overwrites `y`'s storage, the saved reference still points to `y`, whose values are now wrong for the derivative. To catch this, `save_for_backward` pairs every saved `Tensor` with its `t.data._version` at save time, and `saved_tensors` checks whether `t.data._version` still equals the saved version when backward reads it. Because `_version` lives on the shared `dyad.Storage`, mutating through a slice view or even through `y.detach()` bumps the exact same counter and triggers the exact same error.
2. **Leaf refusal under grad mode.** A leaf tensor with `requires_grad=True` sits at the root of the graph with no `grad_fn` to rewire, so mutating it in place while `_grad_enabled` is `True` would silently corrupt gradients without leaving a graph record. PyTorch refuses this immediately before mutating storage. Inside `with no_grad():`, `_grad_enabled` is `False`, so leaf in-place updates (such as optimizer weight steps) are allowed.
3. **Non-leaf graph rewiring.** Mutating a non-leaf tensor `y` in place is legal as long as no earlier node saved `y` for backward. The op mutates `y.data` in place (bumping `Storage._version`) and **replaces `y.grad_fn`** with a new backward node whose `next_edges` point to `y`'s *previous* `grad_fn` (and to `other`'s edge, if any). For `mul_`, the backward formula needs `y`'s *pre-mutation* value to differentiate with respect to `other`, so `mul_` clones a detached snapshot of `self.data` and constructs `MulBackward` *before* mutating `self.data` (which also ensures self-aliasing `y.mul_(y)` saves `other` at version `0` and triggers the stale-version error, matching PyTorch 2.15).

![ExpBackward saves y at version 0, y.add_(1.0) bumps Storage._version to 1, and backward raises RuntimeError on version mismatch.](assets/version-counter-check.svg)

> [!CHECK Let `w = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)` and `e = w.exp()`. Compare what happens during `e.sum().backward()` if you first run `e.detach().add_(1.0)` versus running `y = w + 1.0; y.add_(2.0); y.sum().backward()`.]
> `ExpBackward` saves `(e, version=0)`. Calling `e.detach().add_(1.0)` bypasses leaf checks (the detached tensor has `requires_grad=False`), but mutates the shared `dyad.Storage`, bumping `e.data._version` from `0` to `1`. During `e.sum().backward()`, `ExpBackward.saved_tensors` sees `1 != 0` and raises `RuntimeError`. By contrast, `AddBackward` saves no tensors at all, so `y = w + 1.0; y.add_(2.0)` rewires `y.grad_fn` cleanly and backward succeeds with `w.grad = [1.0, 1.0]`.

## Specification

Write `_check_inplace`, `FillBackward`, `CopyBackward`, `Tensor.add_`, `Tensor.mul_`, `Tensor.fill_`, `Tensor.zero_`, `Tensor.copy_`, and extend `Node.save_for_backward` and `Node.saved_tensors`.

```python
class Node:
    def save_for_backward(self, *tensors): ...
    @property
    def saved_tensors(self): ...

def _check_inplace(t): ...

class FillBackward(Node):
    def __init__(self, x): ...
    def apply(self, grad): ...

class CopyBackward(Node):
    def __init__(self, dst, src): ...
    def apply(self, grad): ...

class Tensor:
    def add_(self, other): ...
    def mul_(self, other): ...
    def fill_(self, value): ...
    def zero_(self): ...
    def copy_(self, src): ...
```

### `Node.save_for_backward` and `Node.saved_tensors`

- `save_for_backward(self, *tensors)` stores `(t, t.data._version)` for every `Tensor` argument and `(t, None)` for non-`Tensor` placeholders (such as `None`) in `self._saved`.
- `saved_tensors` first enforces the freed-graph check from `nabla-graph-lifetime` (raising `RuntimeError` with `"second time"` and `"freed"` if `self._freed` is true). Then for each `(t, version)` in `self._saved`, if `t` is a `Tensor` and `t.data._version != version`, raises `RuntimeError` mentioning `"inplace"` and `"version"` (matching PyTorch's `"one of the variables needed for gradient computation has been modified by an inplace operation: ... is at version {cur}; expected version {version} instead."`). Otherwise returns the tuple of saved values.

### `_check_inplace(t)`

- If `_grad_enabled` is true, `t.is_leaf` is true, and `t.requires_grad` is true, raises `RuntimeError("a leaf Variable that requires grad is being used in an in-place operation.")`. Otherwise returns `None`.
- Must keep the exact name `_check_inplace` (required by the test harness and the starter's `Node.save_for_backward` guard).

### `FillBackward` and `CopyBackward`

- `FillBackward(x)` connects `next_edges = (_make_edge(x),)` and records `x`'s `InputMetadata`. `apply(grad)` returns `(zeros_like(grad),)` because overwriting all elements with a constant kills any gradient to the previous computation while still traversing the prior node (so stale saved tensors upstream are still detected).
- `CopyBackward(dst, src)` connects `next_edges = (_make_edge(dst), _make_edge(src))` and records `InputMetadata` for both `dst` and `src` (letting the engine un-broadcast `src`'s gradient if `src` was broadcast into `dst`). `apply(grad)` returns `(zeros_like(grad) if next_edges[0].function is not None else None, grad if next_edges[1].function is not None else None)`.

### In-place `Tensor` methods (`add_`, `mul_`, `fill_`, `zero_`, `copy_`)

Every method calls `_check_inplace(self)` first, mutates `self.data` in place, and returns `self` (the exact same `Tensor` object):

- `add_(other)`: coerces `other` via `_ensure_tensor(other, self)` and calls `self.data.add_(other_t.data)`. If `_grad_enabled and (self.requires_grad or other_t.requires_grad)`, creates `AddBackward(self, other_t)`, assigns `self.grad_fn = node`, `self.output_nr = 0`, and `self.requires_grad = True`.
- `mul_(other)`: coerces `other` via `_ensure_tensor(other, self)`. When `_grad_enabled and (self.requires_grad or other_t.requires_grad)`, *before* mutating `self.data`, captures `old_edge = _make_edge(self)`, `old_meta`, and a detached pre-mutation snapshot `Tensor(self.data.clone(), requires_grad=False)`, constructs `MulBackward(old_snapshot, other_t)`, and overwrites its `next_edges` with `(old_edge, _make_edge(other_t))` and its `input_metadata` with `(old_meta, InputMetadata(other_t.shape, other_t.dtype, other_t.device))`. Then calls `self.data.mul_(other_t.data)`, and if tracking gradients assigns `self.grad_fn = node`, `self.output_nr = 0`, and `self.requires_grad = True`.
- `fill_(value)`: unwraps a 0-d `Tensor` via `value.item()` if needed, calls `self.data.fill_(val)`, and if `_grad_enabled and self.requires_grad`, assigns `self.grad_fn = FillBackward(self)` and `self.output_nr = 0`.
- `zero_()`: delegates to `self.fill_(0)` and returns `self`.
- `copy_(src)`: coerces `src` via `_ensure_tensor(src, self)` and calls `self.data.copy_(src_t.data)`. If `_grad_enabled and (self.requires_grad or src_t.requires_grad)`, assigns `self.grad_fn = CopyBackward(self, src_t)`, `self.output_nr = 0`, and `self.requires_grad = True`.

## Example

Trace two cases in float64:

1. **Valid non-leaf in-place chain:** `x = [2.0, 3.0]`, `z = [4.0, 5.0]` (both `requires_grad=True`).
   - `y = x + 1.0`: `y` is `[3.0, 4.0]`, `y.data._version == 0`, `y.grad_fn` is `AddBackward` (saves nothing).
   - `y.add_(2.0)`: `y` mutates in place to `[5.0, 6.0]`, `y.data._version == 1`, `y.grad_fn` is replaced by a new `AddBackward` pointing to the first `AddBackward`.
   - `y.mul_(z)`: before mutating, `mul_` snapshots `[5.0, 6.0]` and builds `MulBackward(snapshot, z)` wired to the prior `AddBackward` and `AccumulateGrad(z)`. Then `y.data` becomes `[20.0, 30.0]`, `y.data._version == 2`, and `y.grad_fn` becomes that `MulBackward`.
   - `y.sum().backward()`: `MulBackward` reads `snapshot` (version `0 == 0`) and `z` (version `0 == 0`), sending `grad_y = z = [4.0, 5.0]` down both `AddBackward` nodes to `x.grad = [4.0, 5.0]` and `grad_z = snapshot = [5.0, 6.0]` to `z.grad = [5.0, 6.0]`.
2. **Stale saved tensor:** `w = [0.0, 1.0]` (`requires_grad=True`).
   - `e = w.exp()`: `e` is `[1.0, 2.718281828459045]`, `e.data._version == 0`, and `ExpBackward` saves `(e, 0)`.
   - `e.add_(1.0)`: `e` becomes `[2.0, 3.718281828459045]`, `e.data._version == 1`.
   - `e.sum().backward()`: `AddBackward` forwards `[1.0, 1.0]` to `ExpBackward`, whose `self.saved_tensors` sees `e.data._version == 1 != 0` and raises `RuntimeError`.

## Constraints

- Gradients and error conditions are compared against PyTorch 2.15 in float64 (`rtol=1e-9, atol=1e-9`).
- Every in-place method must mutate `self.data` in place and return `self` (`ret is self`).
- Stale saved tensors must be caught even when the mutation happens through a view, a `detach()`ed tensor, or self-aliasing (`y.mul_(y)`).
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

In-place activations (`relu_`), residual additions (`x += f(x)`), and optimizer parameter updates (`p.add_(grad, alpha=-lr)` inside `no_grad()`) save gigabytes of GPU memory in production training. Without storage-level version counters, a single accidental in-place write on a saved activation would silently train on garbage gradients instead of failing loudly with the exact offending tensor.
