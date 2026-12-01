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

Every operation records a backward node only when `_grad_enabled` is true and at least one differentiable operand requires gradients; otherwise it returns `Tensor(out_data, requires_grad=False)`.

- **`Tensor.amax(dim=(), keepdim=False)`**: computes `self.data.amax(dim=dim, keepdim=keepdim)`. When recording gradients, normalizes `dims = _normalize_reduce_dims(None if dim == () else dim, self.ndim)`, constructs `AmaxBackward(self, dims, keepdim)`, wraps `out`, and calls `node.save_for_backward(self, out)`.
- **`Tensor.max(dim=None, keepdim=False)`**:
  - When `dim is None`, returns `self.amax()`.
  - Otherwise computes `res = self.data.max(dim=dim, keepdim=keepdim)` and `norm_dim = _normalize_reduce_dims(dim, self.ndim)[0] if self.ndim else 0`. Wraps `indices = Tensor(res.indices, requires_grad=False)`. When recording gradients, attaches `MaxDimBackward(self, norm_dim, keepdim, res.indices)` to `values`. Returns `dd.MaxResult(values, indices)`.
- **`maximum(a, b)`**: raises `TypeError` if `not isinstance(b, Tensor)`. Computes `dd.maximum(a.data, b.data)` and attaches `MaximumBackward(a, b)` when `a.requires_grad or b.requires_grad`.
- **`relu(x)`**: computes `dd.maximum(x.data, dd.zeros((), dtype=x.dtype, device=x.device))` and attaches `ReluBackward(x)` when `x.requires_grad`.
- **`where(condition, a, b)`**: unwraps `cond_data = condition.data if isinstance(condition, Tensor) else condition`. If neither `a` nor `b` is a `Tensor`, returns `Tensor(dd.where(cond_data, a, b), requires_grad=False)`. Otherwise converts any Python scalar branch with `_ensure_tensor(branch, ref)`, computes `dd.where(cond_data, a_t.data, b_t.data)`, and attaches `WhereBackward(cond_data, a_t, b_t)` when `a_t.requires_grad or b_t.requires_grad`.

### Backward nodes

All five nodes record `next_edges` via `_make_edge` and `input_metadata` via `InputMetadata(t.shape, t.dtype, t.device)` for each differentiable input (never for `condition` or `indices`).

- **`AmaxBackward(x, dims, keepdim)`**: unpacks `(x, out)` from `self.saved_tensors`. Expands both `out` and `grad` to `self.input_shape` via `_expand_reduced_grad`. Builds `mask_dd = (x.data == out_exp.data).to(grad.dtype)` and counts ties per reduced slice (`mask_dd.sum(dim=self.dims, keepdim=True)` when `self.dims` is non-empty, else `dd.ones(self.input_shape, ...)`). Returns `(g_exp * Tensor(mask_dd / counts_dd, requires_grad=False),)`.
- **`MaxDimBackward(x, dim, keepdim, indices_data)`**: when `not self.keepdim and len(self.input_shape) > 0`, unsqueezes both `grad` and `indices_data` along `self.dim`. Allocates `out_dd = dd.zeros(self.input_shape, dtype=grad.dtype, device=grad.device)` and runs `out_dd.scatter_add_(self.dim, idx, g.data)`. If `_grad_enabled and g.requires_grad`, returns `(Tensor(out_dd, requires_grad=True, grad_fn=_ScatterAddBackward(g, self.dim, idx)),)`; else returns `(Tensor(out_dd, requires_grad=False),)`.
- **`MaximumBackward(a, b)`**: saves `(a, b)`. Computes `wa = Tensor((a.data > b.data).to(dtype) + (a.data == b.data).to(dtype) * 0.5, requires_grad=False)` and `wb = Tensor((a.data < b.data).to(dtype) + (a.data == b.data).to(dtype) * 0.5, requires_grad=False)`. Returns `(grad * wa, grad * wb)`, substituting `None` for any operand whose edge has `function is None`.
- **`ReluBackward(x)`**: saves `x`. Returns `(grad * Tensor((x.data > 0).to(grad.dtype), requires_grad=False),)`.
- **`WhereBackward(condition_data, a, b)`**: wraps `cond = Tensor(self.condition_data, requires_grad=False)` and returns `(where(cond, grad, 0.0), where(cond, 0.0, grad))`, substituting `None` for any branch whose edge has `function is None`.

## Example (faded)

With `dd.float64` tensors and `requires_grad=True`:

1. **`amax` versus `max(dim)` on ties.** On `x = [[1.0, 4.0, 4.0], [2.0, 2.0, 2.0]]` with seed `g = [2.0, 6.0]`, `x.amax(dim=1)` gives `x.grad = [[0.0, 1.0, 1.0], [2.0, 2.0, 2.0]]`, while `x.max(dim=1).values` routes everything to `indices = [1, 0]` giving `x.grad = [[0.0, 2.0, 0.0], [6.0, 0.0, 0.0]]`.
2. **`relu` at zero.** On `r = [-2.0, 0.0, 3.0]` with seed `[5.0, 7.0, 9.0]`, `relu(r)` gives `r.grad = [0.0, 0.0, 9.0]`.
3. **Elementwise `maximum` on ties (your turn).** On `a = [1.0, 3.0, 5.0]` and `b = [2.0, 3.0, 4.0]` with seed `[4.0, 6.0, 8.0]`, apply the tie-splitting rule to verify `a.grad == [0.0, 3.0, 8.0]` and `b.grad == [4.0, 3.0, 0.0]`.

## Constraints

- Forward outputs and gradients are compared against PyTorch 2.15 in float64 (`rtol=1e-9, atol=1e-9`) and float32 (`rtol=1e-5, atol=1e-6`), and smooth (tie-free, kink-free) inputs are verified with `gradcheck` in float64.
- Calling `apply(grad)` on all five backward nodes with `_grad_enabled = True` and a differentiable `grad` must return differentiable `Tensor` outputs (`requires_grad=True`, `grad_fn is not None`).
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

`relu` is the classic piecewise-linear activation, `where` and `masked_fill` implement causal and padding attention masks without leaking gradients through masked positions, and `amax` is the numerical-stability shift inside `logsumexp` and `softmax` (coming soon in this module). Matching PyTorch's exact tie and zero conventions guarantees deterministic training behavior even on quantized or symmetric inputs.
