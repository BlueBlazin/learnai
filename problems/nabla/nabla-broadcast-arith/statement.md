After this lesson your engine differentiates all five core arithmetic operations (`+`, `-`, unary `-`, `*`, `/`) across arbitrary broadcast shapes by wiring central un-broadcasting (`sum_to_size`) once into `Engine._run_topo`. This is the second lesson of the gradcheck and arithmetic group.

## What is already in your file

Your file already defines `Node`, `AccumulateGrad`, `_make_edge`, `_ensure_tensor`, `_grad_enabled`, `topo_sort`, `Engine._run_topo` (with the `# nabla-broadcast-arith` hand-off line for broadcast shape mismatches), `Tensor` (`__add__`, `__mul__`, `backward`), `zeros`, `ones`, `numerical_grad`, and `gradcheck`.

This lesson also provides three one-line forwarding helpers on `Tensor` (already complete in your file): `__rsub__` (`other - self`), `__rtruediv__` (`other / self`), and `sum_to_size(*size)` (forwarding to module-level `sum_to_size`).

Search the file for `# ---- nabla-broadcast-arith ----` (two places: `Tensor.__neg__`/`__sub__`/`__truediv__`, and `SumToSizeBackward`/`sum_to_size`/`NegBackward`/`SubBackward`/`DivBackward`) and also replace the `# nabla-broadcast-arith` `raise NotImplementedError` hand-off line inside `Engine._run_topo`.

## Mental model

When an operand of shape `(3, 1)` or `(4,)` broadcasts into `(3, 4)`, each element of the smaller operand feeds multiple positions in the output. By the multivariable chain rule, the gradient with respect to that operand is the **sum** of the upstream gradient over every broadcast dimension:

- Every **leading dimension** added by broadcasting is summed away and dropped.
- Every **size-1 dimension** stretched to size greater than 1 is summed with `keepdim=True` so the size-1 axis stays in place.

Rather than repeating shape-reduction code inside every backward node, PyTorch keeps each backward formula shape-agnostic (`AddBackward` returns `(g, g)`, `MulBackward` returns `(g * b, g * a)`) and calls `sum_to_size(g_in, expected)` **once** inside the engine against `node.input_metadata[i].shape`.

![Broadcast forward (3, 1) + (1, 4) -> (3, 4) and central sum_to_size backward reducing axis 1 to (3, 1) and axis 0 to (1, 4).](assets/broadcast-sum-to-size.svg)

Two design properties keep higher-order differentiation working later without rewriting any node:

1. **`sum_to_size` is itself differentiable.** Calling `sum_to_size(t, shape)` when `_grad_enabled` and `t.requires_grad` are true attaches `SumToSizeBackward`. Its backward expands the upstream gradient back to `t`'s original shape using differentiable `nabla` ops (`grad + zeros(self.input_shape, ...)` broadcasts `grad` without needing `Tensor.expand`, which arrives in a later lesson).
2. **All backward formulas use `nabla` ops.** `NegBackward`, `SubBackward`, and `DivBackward` compute their gradients with `nabla` arithmetic (`-grad`, `grad / b`, `-grad * (a / b) / b` or `-grad * a / (b * b)`), returning `None` for any operand whose edge has `function is None`.

> [!CHECK Suppose `a` has shape `(2, 1, 4)` and `b` has shape `(3, 4)`. What is the shape of `y = a + b`, and which axes must `sum_to_size` reduce for `a.grad` and for `b.grad`?]
> `y` has shape `(2, 3, 4)`. For `a` of shape `(2, 1, 4)`, `sum_to_size` sums axis `1` with `keepdim=True`, keeping the size-1 axis so `a.grad` has shape `(2, 1, 4)`. For `b` of shape `(3, 4)`, `sum_to_size` sums leading axis `0` and reshapes to drop it, giving `b.grad` of shape `(3, 4)`.

## Specification

Write `SumToSizeBackward`, `sum_to_size`, `NegBackward`, `SubBackward`, `DivBackward`, `Tensor.__neg__`, `Tensor.__sub__`, `Tensor.__truediv__`, and update `Engine._run_topo`.

### `sum_to_size` and `SumToSizeBackward`

```python
class SumToSizeBackward(Node):
    def __init__(self, x): ...
    def apply(self, grad): ...

def sum_to_size(t, shape): ...
```

- **`sum_to_size(t, shape)`**:
  - Normalizes `shape` to a tuple. If `t.shape` already equals `shape`, returns `t` directly (the same object).
  - Validates that `shape` can broadcast to `t.shape`: the target rank must be at most `t.ndim`, and every right-aligned dimension pair `(s_target, s_cur)` must satisfy `s_target == s_cur` or `s_target == 1`. Otherwise raises `RuntimeError`.
  - Sums `t`'s data over all leading axes beyond `len(shape)` and over every trailing axis where `s_target == 1` and `s_cur != 1`, producing output shape `shape` (dropping leading axes while preserving right-aligned size-1 axes).
  - Attaches `SumToSizeBackward(t)` whenever `_grad_enabled` and `t.requires_grad` are both true (including rank-only squeezes such as `(1, 3) -> (3,)` that preserve element count); otherwise returns a non-differentiable `Tensor` (`requires_grad=False`).
- **`SumToSizeBackward(x)`**:
  - Records a single input edge and `InputMetadata(x.shape, x.dtype, x.device)` for `x`, storing `x.shape`.
  - `apply(grad)` returns `(None,)` when `x`'s edge has no target function, `(grad,)` when `grad.shape` already equals `x.shape`, and otherwise returns a 1-tuple broadcasting `grad` back to `x.shape` using differentiable `nabla` operations (for instance, adding a zero tensor of shape `x.shape` with matching dtype and device).

### `Engine._run_topo` extension

Inside `Engine._run_topo`, replace the `# nabla-broadcast-arith` `raise NotImplementedError` hand-off by reducing any input gradient whose shape differs from the corresponding `InputMetadata.shape` via `sum_to_size` before delivering it to the target node's buffer.

### `NegBackward`, `SubBackward`, `DivBackward` and `Tensor` operators

```python
class Tensor:
    def __neg__(self): ...
    def __sub__(self, other): ...
    def __truediv__(self, other): ...

class NegBackward(Node):
    def __init__(self, x): ...
    def apply(self, grad): ...

class SubBackward(Node):
    def __init__(self, a, b): ...
    def apply(self, grad): ...

class DivBackward(Node):
    def __init__(self, a, b): ...
    def apply(self, grad): ...
```

All three operators attach their backward node only when `_grad_enabled` is true and at least one operand requires gradients; binary operators promote non-`Tensor` right-hand operands via `_ensure_tensor(other, self)`. Each backward node records `next_edges` and `input_metadata` in operand order, computes its VJP using differentiable `nabla` operations (without detaching saved tensors), and substitutes `None` for any operand whose edge has no target function.

- **`Tensor.__neg__` and `NegBackward(x)`**: computes $-x$ elementwise; `apply(grad)` returns the negated upstream gradient $(-g,)$.
- **`Tensor.__sub__` and `SubBackward(a, b)`**: computes $a - b$ with broadcasting; `apply(grad)` returns $(g, -g)$ (with `None` for any non-grad edge).
- **`Tensor.__truediv__` and `DivBackward(a, b)`**: computes $a / b$ with broadcasting and saves $(a, b)$ for backward; `apply(grad)` returns $\bigl(g / b,\; -g \cdot a / b^2\bigr)$ (or the equivalent $-g \cdot (a / b) / b$) using differentiable `nabla` operations, with `None` for any non-grad edge.

## Example (faded)

Let `a = [[2.0], [4.0]]` (shape `(2, 1)`) and `b = [1.0, 2.0, 4.0]` (shape `(3,)`), both `dd.float64` with `requires_grad=True`, and compute `out = (a - b) / b` with seed `g = [[1.0, 2.0, 4.0], [2.0, 4.0, 8.0]]`:

1. **Forward.** `a` and `b` broadcast to `(2, 3)`: `a - b = [[1.0, 0.0, -2.0], [3.0, 2.0, 0.0]]` and `out = [[1.0, 0.0, -0.5], [3.0, 1.0, 0.0]]`.
2. **Gradient for `a`.** `DivBackward` passes `g / b = [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]` into `SubBackward`, which passes it unchanged to `a`'s edge. Because `a`'s `InputMetadata` has shape `(2, 1)`, `Engine._run_topo` calls `sum_to_size(..., (2, 1))`, summing axis `1` with `keepdim=True` to obtain `a.grad = [[3.0], [6.0]]`.
3. **Gradient for `b` (your turn).** Combine the denominator branch `-g * out / b` from `DivBackward` and the right-hand branch `-g / b` from `SubBackward`, then apply `sum_to_size(..., (3,))` along axis `0`. Verify that `b.grad == [-10.0, -5.0, -2.5]` and run your `gradcheck` on `(a, b)`.

## Constraints

- Forward outputs and gradients are compared against PyTorch 2.15 in float64 (`rtol=1e-9, atol=1e-9`) and float32 (`rtol=1e-5, atol=1e-6`), and checked with `gradcheck` in float64.
- Every backward `apply` method (`SumToSizeBackward`, `NegBackward`, `SubBackward`, `DivBackward`) must use differentiable `nabla` operations so calling `apply` with `_grad_enabled = True` preserves `requires_grad=True` and `grad_fn`.
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

Every linear layer broadcasts a bias vector `(H,)` across `(B, H)`, attention broadcasts masks of shape `(B, 1, T, T)`, and normalization broadcasts scale and shift parameters `(D,)` across tokens. Centralizing `sum_to_size` inside the autograd engine ensures every new operation you add in later lessons automatically supports broadcasting without duplicating reduction logic.
