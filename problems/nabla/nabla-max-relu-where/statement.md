After this lesson your engine differentiates piecewise-linear and selection operations (`amax`, `max`, `maximum`, `relu`, and `where`), matching PyTorch 2.15's exact tie and boundary subgradient conventions. This is the final lesson of the shape, reductions, and selection group.

## What is already in your file

Your file already defines `Node`, `_make_edge`, `_ensure_tensor`, `_grad_enabled`, `_normalize_reduce_dims`, `_expand_reduced_grad`, `Tensor` (arithmetic, shape ops, `sum`, `mean`, `backward`), `gradcheck`, and `dyad`'s `dd.MaxResult`, `dd.zeros`, `dd.ones`, `dd.maximum`, `dd.where`, and `scatter_add_`.

This lesson also provides several helpers (already complete in your file):

- `_ScatterAddBackward(src, dim, index_data)`: the backward node for `scatter_add_` used by `MaxDimBackward` when `_grad_enabled and g.requires_grad` are true so higher-order differentiation stays wired.
- `minimum(a, b)` (defined via `-maximum(-a, -b)`), plus forwarding methods on `Tensor`: `relu()`, `maximum(other)`, `minimum(other)`, `amin(dim=(), keepdim=False)`, `masked_fill(mask, value)` (forwarding to `where(mask, value, self)`), `argmax`, `argmin`, and all six comparison operators (`__eq__`, `__ne__`, `__lt__`, `__le__`, `__gt__`, `__ge__`, each returning a `bool` `Tensor` with `requires_grad=False`).

Search the file for `# ---- nabla-max-relu-where ----`: your stubs sit in two places (`Tensor.amax` and `Tensor.max`, and `AmaxBackward`, `MaxDimBackward`, `MaximumBackward`, `ReluBackward`, `WhereBackward`, `maximum`, `relu`, `where`).

## Mental model

Piecewise-linear and selection operations are differentiable everywhere except at **kinks** (`relu(0)`) and **ties** (equal maxima in `amax`, `max(dim)`, and `maximum`). Finite differences cannot tell you the convention at a kink or tie because left and right derivatives disagree. PyTorch 2.15 fixes a specific subgradient rule for every operation:

| operation | away from ties / kinks | at ties or kinks (PyTorch 2.15) | backward mechanism |
|---|---|---|---|
| `relu(x)` | $g$ where $x > 0$, else $0$ | $\text{relu}'(0) = 0$ (strict `x > 0`, not `x >= 0`) | `grad * mask` with `mask = (x.data > 0).to(grad.dtype)` |
| `amax(dim, keepdim)` | $g$ to the maximum element | splits $g / k$ **evenly** across all $k$ tied maxima | expand `out` and `grad` via `_expand_reduced_grad`, build `mask / count`, multiply `g_exp * weight` |
| `max(dim, keepdim)` | $g$ to the argmax element | routes **all** of $g$ to the **single** returned `indices` position | unsqueeze when `not keepdim` and `ndim > 0`, `scatter_add_` into zeros, attach `_ScatterAddBackward` if `_grad_enabled and g.requires_grad` |
| `maximum(a, b)` | $g$ to the larger operand | splits $g / 2$ to **each** operand where `a == b` | `wa = (a > b) + 0.5 * (a == b)`, `wb = (a < b) + 0.5 * (a == b)`, multiply by `grad` |
| `where(cond, a, b)` | $g$ to `a` if `cond`, else `b` | `cond` is non-differentiable (no edge for `cond`) | `ga = where(cond, grad, 0.0)`, `gb = where(cond, 0.0, grad)` |

Notice the key contrast between `x.amax(dim=1)` (and `x.max()` with `dim=None`) versus `x.max(dim=1)`: `amax` returns only values and distributes gradients equally across every tied maximum, while `max(dim)` returns `MaxResult(values, indices)` and routes 100% of the gradient to the single index reported in `indices`.

Every backward node writes its gradient combination in differentiable `nabla` ops (`g_exp * weight`, `grad * mask`, `where(cond, grad, 0.0)`, or `_ScatterAddBackward` for `MaxDimBackward`) so calling `apply` with `_grad_enabled = True` preserves `requires_grad=True` and `grad_fn`. Central un-broadcasting in `Engine._run_topo` handles broadcast shapes for `maximum` and `where` automatically.

> [!CHECK Let `x = [[1.0, 4.0, 4.0], [2.0, 2.0, 2.0]]` and seed `g = [2.0, 6.0]`. What is `x.grad` after `x.amax(dim=1).backward(g)` versus after `x.max(dim=1).values.backward(g)`?]
> For `amax(dim=1)`, ties split evenly: row 0 splits `2.0` across two `4.0`s (`[0.0, 1.0, 1.0]`) and row 1 splits `6.0` across three `2.0`s (`[2.0, 2.0, 2.0]`). For `max(dim=1)`, `indices` picks the first maximum `[1, 0]` and routes all of `g` there: `[[0.0, 2.0, 0.0], [6.0, 0.0, 0.0]]`.

## Specification

Write `AmaxBackward`, `MaxDimBackward`, `MaximumBackward`, `ReluBackward`, `WhereBackward`, `Tensor.amax`, `Tensor.max`, `maximum`, `relu`, and `where`.

```python
class Tensor:
    def amax(self, dim=(), keepdim=False): ...
    def max(self, dim=None, keepdim=False): ...

def maximum(a, b): ...
def relu(x): ...
def where(condition, a, b): ...

class AmaxBackward(Node):
    def __init__(self, x, dims, keepdim): ...
    def apply(self, grad): ...

class MaxDimBackward(Node):
    def __init__(self, x, dim, keepdim, indices_data): ...
    def apply(self, grad): ...

class MaximumBackward(Node):
    def __init__(self, a, b): ...
    def apply(self, grad): ...

class ReluBackward(Node):
    def __init__(self, x): ...
    def apply(self, grad): ...

class WhereBackward(Node):
    def __init__(self, condition_data, a, b): ...
    def apply(self, grad): ...
```

### Forward methods and functions

Every operation attaches a backward node only when `_grad_enabled` is true and at least one differentiable operand requires gradients; otherwise it returns a non-differentiable `Tensor` (`requires_grad=False`).

- **`Tensor.amax(dim=(), keepdim=False)`**: computes the maximum over all axes when `dim` is `()` or `None`, or over the specified axis/axes. When recording gradients, normalizes the reduced axes via `_normalize_reduce_dims` (treating `()` as all axes), attaches `AmaxBackward(self, dims, keepdim)`, and saves `(self, out)` for backward.
- **`Tensor.max(dim=None, keepdim=False)`**:
  - When `dim is None`: raises `TypeError` if `keepdim` is `True` (matching PyTorch 2.15); otherwise delegates to `self.amax()` (splitting ties evenly).
  - When `dim` is an integer: computes `(values, indices)` along `dim` with `keepdim`, wraps `indices` as a non-differentiable `Tensor` (`requires_grad=False`), attaches `MaxDimBackward(self, norm_dim, keepdim, res.indices)` to `values` when recording gradients (normalizing negative `dim`, using `0` for 0-D tensors), and returns `dd.MaxResult(values, indices)`.
- **`maximum(a, b)`**: raises `TypeError` if `b` is not a `Tensor`; computes elementwise $\max(a, b)$ with broadcasting and attaches `MaximumBackward(a, b)` when either operand requires gradients.
- **`relu(x)`**: computes elementwise $\max(x, 0)$ (preserving dtype and device) and attaches `ReluBackward(x)` when `x.requires_grad` is true.
- **`where(condition, a, b)`**: accepts either a `nabla.Tensor` or a raw `dyad.Tensor` boolean mask as `condition`. If neither `a` nor `b` is a `Tensor`, returns a non-differentiable `Tensor` with the selected values; otherwise promotes any Python scalar branch via `_ensure_tensor`, computes the elementwise selection with broadcasting, and attaches `WhereBackward(cond_data, a_t, b_t)` when either tensor branch requires gradients.

### Backward nodes

All five nodes record `next_edges` and `input_metadata` for each differentiable tensor input only (never for `condition` or `indices`), return `None` for any operand whose edge has no target function, and preserve differentiability under `_grad_enabled = True`.

- **`AmaxBackward(x, dims, keepdim)`**: unpacks `(x, out)` from saved tensors, expands both `out` and `grad` to `x.shape` via `_expand_reduced_grad`, counts how many positions tie the maximum along `dims` (treating a 0-D empty `dims` as count `1`), and scales the expanded gradient by $1 / k$ on tied maxima and $0$ elsewhere using differentiable `nabla` arithmetic.
- **`MaxDimBackward(x, dim, keepdim, indices_data)`**: re-inserts axis `dim` on both `grad` and `indices_data` when `not keepdim` and `x.ndim > 0`, scatters the upstream gradient into a zero tensor of `x.shape` at `indices` via `scatter_add_`, and attaches `_ScatterAddBackward(g, dim, idx)` **only** when both `_grad_enabled` and `g.requires_grad` are true (otherwise returning a non-differentiable `Tensor` with `requires_grad=False`).
- **`MaximumBackward(a, b)`**: saves `(a, b)` and multiplies `grad` by elementwise weights $1$ where strictly larger, $0.5$ where equal, and $0$ where strictly smaller for each operand using differentiable `nabla` arithmetic (returning `None` for any non-grad edge).
- **`ReluBackward(x)`**: saves `x` and multiplies `grad` by the strict indicator $\mathbf{1}[x > 0]$ (so $\text{relu}'(0) = 0$) using differentiable `nabla` arithmetic.
- **`WhereBackward(condition_data, a, b)`**: routes `grad` to `a` where `condition` is true (else `0.0`) and to `b` where `condition` is false (else `0.0`) using differentiable `where`, returning `None` for any non-grad branch.

## Verification

Check your implementation against these float64 boundary and tie targets (and run `gradcheck` on tie-free, kink-free inputs):

| operation | inputs and seed `g` | expected gradient(s) |
|---|---|---|
| `x.amax(dim=1)` | `x = [[1, 4, 4], [2, 2, 2]]`, `g = [2, 6]` | `dx = [[0, 1, 1], [2, 2, 2]]` |
| `x.max(dim=1).values` | `x = [[1, 4, 4], [2, 2, 2]]`, `g = [2, 6]` | `dx = [[0, 2, 0], [6, 0, 0]]` |
| `relu(r)` | `r = [-2, 0, 3]`, `g = [5, 7, 9]` | `dr = [0, 0, 9]` |
| `maximum(a, b)` | `a = [1, 3, 5]`, `b = [2, 3, 4]`, `g = [4, 6, 8]` | `da = [0, 3, 8]`, `db = [4, 3, 0]` |

## Constraints

- Forward outputs and gradients are compared against PyTorch 2.15 in float64 (`rtol=1e-9, atol=1e-9`) and float32 (`rtol=1e-5, atol=1e-6`), and smooth (tie-free, kink-free) inputs are verified with `gradcheck` in float64.
- Calling `apply(grad)` on all five backward nodes with `_grad_enabled = True` and a differentiable `grad` must return differentiable `Tensor` outputs (`requires_grad=True`, `grad_fn is not None`).
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

`relu` is the classic piecewise-linear activation, `where` and `masked_fill` implement causal and padding attention masks without leaking gradients through masked positions, and `amax` is the numerical-stability shift inside `logsumexp` and `softmax` (coming soon in this module). Matching PyTorch's exact tie and zero conventions guarantees deterministic training behavior even on quantized or symmetric inputs.
