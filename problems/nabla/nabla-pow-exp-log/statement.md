After this lesson your engine differentiates scalar and tensor powers (`**`), square root (`sqrt`), exponential (`exp`), and natural logarithm (`log`), including PyTorch's zero-boundary rules at `x == 0` and `y == 0`. This is the final lesson of the gradcheck and arithmetic group.

## What is already in your file

Your file already defines `Node`, `AccumulateGrad`, `_make_edge`, `_ensure_tensor`, `_grad_enabled`, `Engine._run_topo` (with central `sum_to_size` un-broadcasting), `Tensor` (`__add__`, `__mul__`, `__neg__`, `__sub__`, `__truediv__`, `backward`), `zeros_like`, `gradcheck`, and `dyad` (`dd.where`).

This lesson also provides four one-line forwarding helpers (already complete in your file): `Tensor.__rpow__` (converting a Python scalar base into a `Tensor` and calling `base ** self`, so `2.0 ** x` differentiates cleanly through `PowTensorBackward`), plus module-level `exp(x)`, `log(x)`, and `sqrt(x)`.

Search the file for `# ---- nabla-pow-exp-log ----`: your stubs sit in two places (`Tensor` methods `__pow__`, `sqrt`, `exp`, `log`, and the five backward nodes `PowScalarBackward`, `PowTensorBackward`, `SqrtBackward`, `ExpBackward`, `LogBackward`).

## Mental model

Elementwise transcendental and power operations illustrate two recurring autograd design choices: **what to save** (input versus output) and **how to guard domain boundaries**.

| forward | saved | VJP (before engine `sum_to_size`) | why this choice |
|---|---|---|---|
| $y = \exp(x)$ | output $y$ | $g \cdot y$ | reuses $\exp(x)$ without recomputing |
| $y = \sqrt{x}$ | output $y$ | $g / (2 y)$ | reuses $\sqrt{x}$ without recomputing |
| $y = \ln(x)$ | input $x$ | $g / x$ | one division, no extra memory beyond $x$ |
| $y = x^c$ (scalar $c$) | input $x$, scalar $c$ | $g \cdot c \cdot x^{c - 1}$ | guard $c = 0 \to 0$ and $c = 1 \to g$ |
| $z = x^y$ (tensor $y$) | $(x, y, z)$ | $g_x = g \cdot y \cdot x^{y - 1}$, $g_y = g \cdot z \cdot \ln(x)$ | guard $y = 0$, $y = 1$, and $x = 0, y \ge 0$ |

Every backward formula stays shape-agnostic because `Engine._run_topo` applies `sum_to_size` centrally. On smooth, non-zero inputs every backward node uses differentiable `nabla` operations so higher-order differentiation works later without rewrites.

At zero boundaries, naive formulas fail with `NaN`:

- For scalar $x^0$, the output is identically $1$, so the true derivative is $0$ everywhere; evaluating $0 \cdot 0^{-1} = 0 \cdot \infty$ yields `NaN`.
- For tensor $x^y$, evaluating $y \cdot x^{y - 1}$ at $x = 0, y = 0$ yields $0 \cdot \infty = \text{NaN}$, and evaluating $z \cdot \ln(x)$ at $x = 0, y \ge 0$ yields $0 \cdot (-\infty) = \text{NaN}$. PyTorch 2.15 defines the base gradient as $0$ where $y = 0$ and $g$ where $y = 1$, and the exponent gradient as $0$ where $x = 0$ and $y \ge 0$. Because `nabla.where` arrives in a later lesson, the zero-guard fallback branch may mask on `.data` with `dd.where` (computing on safe replacements before `.log()` or `**` so no `NaN` enters `dd.where`).

> [!CHECK What happens at `x = 0.0` if `PowScalarBackward` evaluates `grad * c * (x ** (c - 1))` when `c = 0`, and what happens in `PowTensorBackward` if it evaluates `grad * out * x.log()` when `x = 0.0` and `y = 2.0`?]
> Both produce `NaN`: `0 * (0.0 ** -1)` is `0 * inf = NaN`, and `0.0 * log(0.0)` is `0 * (-inf) = NaN`. In both cases the mathematically valid derivative matching PyTorch 2.15 is `0.0`.

## Specification

Write `Tensor.__pow__`, `Tensor.sqrt`, `Tensor.exp`, `Tensor.log`, and the five backward `Node` subclasses.

```python
class Tensor:
    def __pow__(self, exponent): ...
    def sqrt(self): ...
    def exp(self): ...
    def log(self): ...

class PowScalarBackward(Node):
    def __init__(self, x, exponent): ...
    def apply(self, grad): ...

class PowTensorBackward(Node):
    def __init__(self, x, y): ...
    def apply(self, grad): ...

class SqrtBackward(Node):
    def __init__(self, x): ...
    def apply(self, grad): ...

class ExpBackward(Node):
    def __init__(self, x): ...
    def apply(self, grad): ...

class LogBackward(Node):
    def __init__(self, x): ...
    def apply(self, grad): ...
```

### Forward methods

- **`Tensor.__pow__(exponent)`**:
  - If `isinstance(exponent, Tensor)`: computes `out_data = self.data ** exponent.data`. When `_grad_enabled and (self.requires_grad or exponent.requires_grad)`, creates `node = PowTensorBackward(self, exponent)`, `out = Tensor(out_data, requires_grad=True, grad_fn=node)`, calls `node.save_for_backward(self, exponent, out)`, and returns `out`; otherwise returns `Tensor(out_data, requires_grad=False)`.
  - Otherwise (`exponent` is a Python scalar): computes `out_data = self.data ** exponent`. When `_grad_enabled and self.requires_grad`, returns `Tensor(out_data, requires_grad=True, grad_fn=PowScalarBackward(self, exponent))`; otherwise returns `Tensor(out_data, requires_grad=False)`.
- **`Tensor.sqrt()`** and **`Tensor.exp()`**: compute `self.data.sqrt()` / `self.data.exp()`. When `_grad_enabled and self.requires_grad`, create `SqrtBackward(self)` / `ExpBackward(self)`, wrap `out = Tensor(out_data, requires_grad=True, grad_fn=node)`, call `node.save_for_backward(out)`, and return `out`; otherwise return `Tensor(out_data, requires_grad=False)`.
- **`Tensor.log()`**: computes `self.data.log()`. When `_grad_enabled and self.requires_grad`, returns `Tensor(out_data, requires_grad=True, grad_fn=LogBackward(self))`; otherwise returns `Tensor(out_data, requires_grad=False)`.

### Backward nodes

All five nodes record `next_edges` via `_make_edge` and `input_metadata` via `InputMetadata(t.shape, t.dtype, t.device)` in operand order.

- **`PowScalarBackward(x, exponent)`**: stores `self.exponent = exponent` and saves `x`. `apply(grad)` returns `(zeros_like(grad),)` if `c == 0`, `(grad,)` if `c == 1`, and `(grad * c * (x ** (c - 1)),)` otherwise (using differentiable `nabla` ops).
- **`PowTensorBackward(x, y)`**: `apply(grad)` unpacks `(x, y, out)` from `self.saved_tensors`. Computes `gx` only when `self.next_edges[0].function is not None` (else `None`) and `gy` only when `self.next_edges[1].function is not None` (else `None`), returning `(gx, gy)`.
  - When neither `x` nor `y` has any zero entry, `gx` uses differentiable `nabla` ops `grad * y * (x ** (y - 1.0))`. When zeros are present, `gx` is `0.0` where `y == 0`, `grad` where `y == 1`, and `grad * y * (x ** (y - 1))` elsewhere without producing `NaN`.
  - When `x` has no zero entry, `gy` uses differentiable `nabla` ops `grad * out * x.log()`. When `x` has zero entries, `gy` is `0.0` where `(x == 0) & (y >= 0)` and `grad * out * log(x)` elsewhere without evaluating `log(0)` on masked positions.
- **`SqrtBackward(x)`**: `apply(grad)` unpacks `(out,)` from `self.saved_tensors` and returns `(grad / (2.0 * out),)`.
- **`ExpBackward(x)`**: `apply(grad)` unpacks `(out,)` from `self.saved_tensors` and returns `(grad * out,)`.
- **`LogBackward(x)`**: saves `x` in `__init__`. `apply(grad)` unpacks `(x,)` from `self.saved_tensors` and returns `(grad / x,)`.

## Example (faded)

With `dd.float64` tensors and unit seed gradients:

1. **Tensor power.** `x = [2.0, 4.0]`, `y = [3.0, 0.5]` give `z = x ** y = [8.0, 2.0]`, `x.grad = [3 * 2^2, 0.5 * 4^(-0.5)] = [12.0, 0.25]`, and `y.grad = [8 * ln(2), 2 * ln(4)] = [5.545177444, 2.772588722]`.
2. **Zero-exponent guard.** `([0.0, 2.0, -3.0] ** 0)` gives `x.grad = [0.0, 0.0, 0.0]` with no `NaN`.
3. **Transcendentals (your turn).** Verify with `backward()` and your `gradcheck` that `sqrt([1.0, 4.0, 9.0]).grad == [0.5, 0.25, 1/6]`, `log([1.0, 2.0, 4.0]).grad == [1.0, 0.5, 0.25]`, and `exp([0.0, 1.0, 2.0]).grad == [1.0, 2.718281828, 7.389056099]`.

## Constraints

- Forward outputs and gradients are compared against PyTorch 2.15 in float64 (`rtol=1e-9, atol=1e-9`) and float32 (`rtol=1e-5, atol=1e-6`), and verified with `gradcheck` in float64.
- On positive non-zero inputs with `_grad_enabled = True`, all five backward nodes (`PowScalarBackward` for $c \notin \{0, 1\}$, `PowTensorBackward`, `SqrtBackward`, `ExpBackward`, `LogBackward`) must return differentiable `Tensor` outputs (`requires_grad=True`, `grad_fn is not None`).
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

Square roots normalize variance in LayerNorm and RMSNorm, exponentials power softmax and attention probabilities, logarithms define cross-entropy and KL divergence, and powers appear in Adam's bias corrections and polynomial activations. Saving outputs on `exp` and `sqrt` eliminates redundant transcendental passes, and guarding zero boundaries prevents `NaN` gradients from destroying training runs.
