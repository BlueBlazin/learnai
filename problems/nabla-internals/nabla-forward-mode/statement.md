After this lesson your library computes forward-mode Jacobian-vector products (`DualTensor` and `jvp`) in a single forward pass with no tape, and composes forward mode with reverse-mode `nabla.grad` to compute forward-over-reverse Hessian-vector products automatically. This is the second lesson of the hooks and forward mode group.

## What is already in your file

Your file already defines:

- Full differentiable `nabla.Tensor` operations (`+`, `-`, `*`, `/`, `**`, `@`, `exp`, `log`, `sqrt`, `tanh`, `sigmoid`, `relu`, `sum`, `mean`, `reshape`, `transpose`, `where`, `zeros_like`, `ones_like`) and `_ensure_tensor(x, like)`.
- `nabla.grad` and `nabla.hvp` (reverse-over-reverse).
- Six given members on `DualTensor`: the `shape` property and the five reflected operators `__radd__`, `__rsub__`, `__rmul__`, `__rtruediv__`, and `__rpow__`, each forwarding through `self._lift(other)`.

Search the file for `# ---- nabla-forward-mode ----`: your stubs for `DualTensor` and `jvp` sit at the end of the file, right above `# ---- nabla-forward-mode (given) ----`.

## Mental model

Reverse mode propagates sensitivity backward from outputs to inputs, computing a vector-Jacobian product $v^\top J_f(x)$ in one pass per output scalar. Forward mode runs the dual direction: it attaches a directional perturbation (tangent) $\dot{x}$ to each input primal $x$ and propagates the pair $(x, \dot{x})$ forward through every operation, computing the Jacobian-vector product $J_f(x)\,\dot{x}$ in one pass per input direction with no computation graph saved.

1. **Dual arithmetic.** Think of a dual number $x + \dot{x}\,\varepsilon$ with $\varepsilon^2 = 0$. Expanding any smooth function $f(x + \dot{x}\,\varepsilon) = f(x) + (J_f(x)\,\dot{x})\,\varepsilon$ gives the tangent rule directly:
   - Linear ops (addition, subtraction, negation, `sum`, `mean`, `reshape`, `transpose`): apply the same operation to `primal` and `tangent`.
   - Bilinear ops (`*`, `@`): product rule $\dot{(a \circ b)} = \dot{a} \circ b + a \circ \dot{b}$.
   - Quotient (`/`): with $q = a / b$, $\dot{q} = (\dot{a} - q\,\dot{b}) / b$.
   - Powers (`a ** b`): for scalar $c$ (with $c = 0 \Rightarrow \dot{p} = 0$, $c = 1 \Rightarrow \dot{p} = \dot{a}$) or constant `Tensor` exponent $e$, $\dot{p} = e\,a^{e - 1}\,\dot{a}$ (with $0$ wherever $e = 0$, avoiding `log(a)` so $a = 0$ and $a < 0$ never produce `NaN`); for `DualTensor` exponent $(e, \dot{e})$ on positive base $a$, $\dot{p} = e\,a^{e - 1}\,\dot{a} + p\,\log(a)\,\dot{e}$.
   - Elementwise nonlinearities: `exp` $\to p\,\dot{x}$, `log` $\to \dot{x} / x$, `sqrt` $\to \dot{x} / (2p)$, `tanh` $\to (1 - p^2)\,\dot{x}$, `sigmoid` $\to p(1 - p)\,\dot{x}$, `relu` $\to \mathbb{1}[x > 0]\,\dot{x}$ (subgradient `0` at $x = 0$, matching PyTorch).
2. **Forward-over-reverse for free.** Because both `primal` and `tangent` are ordinary `nabla.Tensor` objects and every tangent rule is written using differentiable `nabla.Tensor` operations (never detaching or writing on raw `.data` except for a constant boolean indicator like `relu`'s mask), passing an input `x` with `requires_grad=True` into `jvp(f, x, v)` builds a reverse-mode graph on the scalar output tangent $\dot{y} = \nabla f(x) \cdot v$. Calling `nabla.grad(tangent, x)` then differentiates $\dot{y}$ with respect to $x$, yielding the exact Hessian-vector product $H(x)\,v$ in one forward pass plus one reverse pass.

![Forward-mode JVP propagation and forward-over-reverse HVP composition.](assets/forward-vs-reverse.svg)

> [!CHECK Suppose `f(x) = (x * x + 3.0 * x)` at `x = [2.0, -1.0]` with `v = [1.0, 0.5]`. Trace the primal and tangent through `u * u`, `3.0 * u`, and their sum.]
> For `u = ([2.0, -1.0], [1.0, 0.5])`: `u * u` has primal `[4.0, 1.0]` and tangent `v*x + x*v = [4.0, -1.0]`; `3.0 * u` lifts `3.0` to `(3.0, 0.0)`, giving primal `[6.0, -3.0]` and tangent `[3.0, 1.5]`; adding them gives primal `[10.0, -2.0]` and tangent `[7.0, 0.5]`, which equals `(2*x + 3) * v`.

## Specification

Write `DualTensor` (all methods before the `# ---- nabla-forward-mode (given) ----` banner) and `jvp`.

```python
class DualTensor:
    def __init__(self, primal, tangent): ...
    def _lift(self, other): ...
    def __add__(self, other): ...
    def __sub__(self, other): ...
    def __neg__(self): ...
    def __mul__(self, other): ...
    def __truediv__(self, other): ...
    def __pow__(self, exponent): ...
    def __matmul__(self, other): ...
    def exp(self): ...
    def log(self): ...
    def sqrt(self): ...
    def tanh(self): ...
    def sigmoid(self): ...
    def relu(self): ...
    def sum(self, dim=None, keepdim=False): ...
    def mean(self, dim=None, keepdim=False): ...
    def reshape(self, *shape): ...
    def transpose(self, dim0, dim1): ...

def jvp(func, primals, tangents): ...
```

### `DualTensor`

- `__init__(self, primal, tangent)`: requires both `primal` and `tangent` to be `nabla.Tensor` instances (else raises `TypeError`) with identical `.shape` (else raises `RuntimeError`). Stores `self.primal` and `self.tangent`.
- `_lift(self, other)`: called by binary ops and by the given reflected operators (`__radd__`, `__rsub__`, `__rmul__`, `__rtruediv__`, `__rpow__`). Returns `other` unchanged if it is already a `DualTensor`; otherwise converts `other` with `_ensure_tensor(other, self.primal)` and wraps it as `DualTensor(t, zeros_like(t))`. Note that reflected operators handle Python scalars on the left (for example `2.0 + d`, `2.0 ** d`), while constant `nabla.Tensor` operands appear on the right (for example `d + c`, `d @ W`).
- Binary ops (`__add__`, `__sub__`, `__mul__`, `__truediv__`, `__matmul__`) lift `other` and apply the standard dual rules using differentiable `nabla.Tensor` operations (broadcasting works automatically through `nabla.Tensor` ops).
- `__pow__(self, exponent)` handles three cases:
  - `DualTensor` exponent: computes $p = a^e$ and $\dot{p} = e\,a^{e-1}\,\dot{a} + p\,\log(a)\,\dot{e}$.
  - Constant `Tensor` exponent: avoids `log(a)` and handles $e = 0$ safely with `where` so zero and negative bases never produce `NaN`, matching PyTorch 2.15.
  - Python scalar exponent: handles `0` (zero tangent of matching shape) and `1` (returns `self.tangent`), and $c\,a^{c-1}\,\dot{a}$ otherwise.
- Unary, reduction, and shape ops (`__neg__`, `exp`, `log`, `sqrt`, `tanh`, `sigmoid`, `relu`, `sum(dim=None, keepdim=False)`, `mean(dim=None, keepdim=False)`, `reshape(*shape)`, `transpose(dim0, dim1)`) each return a new `DualTensor` with the primal and tangent rules above. For `relu`, the tangent mask is `(self.primal.data > 0).to(self.primal.dtype)` wrapped as a non-grad `Tensor` so `x == 0` gets tangent `0` and the multiplication stays differentiable in `self.tangent`.

### `jvp(func, primals, tangents)`

- `primals` and `tangents` may each be a single `Tensor` or a tuple/sequence of `Tensor`s.
- If `primals` and `tangents` have different lengths, raises `ValueError`.
- Wraps each `(p, t)` pair into `DualTensor(p, t)` (inheriting `TypeError` / `RuntimeError` validation from `DualTensor.__init__`) and calls `func(duals[0])` when `primals` was a single `Tensor`, or `func(*duals)` when `primals` was a tuple/sequence.
- If `func` returns a single `DualTensor`, returns `(out.primal, out.tangent)`.
- If `func` returns a tuple of `DualTensor`s, returns `(tuple_of_primals, tuple_of_tangents)`.
- Otherwise raises `TypeError`.

## Verification table

Confirm your implementation matches these float64 outcomes (verified against PyTorch 2.15 `torch.func.jvp`):

| expression | expected `(primal, tangent)` |
|---|---|
| `jvp(lambda u: u * u + 3.0 * u, [2.0, -1.0], [1.0, 0.5])` | `([10.0, -2.0], [7.0, 0.5])` |
| `jvp(lambda u, w: (u @ w).sum(), ([[1,2],[3,4]], [[0.5,-1],[2,0.3]]), ([[0.1,-0.2],[0.3,0.4]], [[-0.5,0.2],[0.1,-0.3]]))` | `(11.8, -2.14)` (equals `(ga*va).sum() + (gb*vb).sum()`) |
| `jvp(lambda u: u ** tensor([2.0, 3.0, 0.0]), [0.0, -2.0, 3.0], [1.0, 1.0, 0.5])` | `([0.0, -8.0, 1.0], [0.0, 12.0, 0.0])` (no `NaN`s) |
| `q(t) = (t**3).sum() + 0.5 * ((t*t).sum()**2)` at `x = [1.0, -2.0]` (`requires_grad=True`), `v = [0.5, 1.5]`; `_, t = jvp(q, x, v); grad(t, x)[0]` | `t == -5.5`, `grad(t, x)[0] == [-2.0, 17.0]` (matches `hvp(q, x, v)[1]`) |
| `jvp(lambda u: 2.0 ** u, [1.0, 3.0], [0.5, -0.25])` | `([2.0, 8.0], [0.693147..., -1.386294...])` |

## Constraints

- Primals, tangents, and forward-over-reverse HVPs are compared against PyTorch 2.15 (`torch.func.jvp` and `torch.autograd.grad`) in float64 (`rtol=1e-9, atol=1e-9`).
- Every `DualTensor` operation must preserve the reverse-mode computation graph on `tangent` whenever `primal` requires grad, so forward-over-reverse second derivatives work without extra flags.
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

Forward-mode AD computes directional derivatives with zero activation memory (no graph saved for the forward pass) and runs in $O(k)$ passes for functions $\mathbb{R}^k \to \mathbb{R}^m$ with few inputs and many outputs (such as Jacobians of ODE solvers, physics simulations, or neural-tangent kernels). Composing forward-mode JVP inside reverse-mode `grad` (forward-over-reverse) is also the fastest and most memory-efficient way to compute exact Hessian-vector products in PyTorch (`torch.func.jvp` + `torch.func.grad`).
