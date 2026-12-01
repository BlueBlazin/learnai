## The idea

Piecewise-linear and selection operations route upstream gradients along active branches, with specific subgradient conventions at ties and kinks matching PyTorch 2.15:

- **`relu(x)` (`ReluBackward`).** Differentiable everywhere except $x = 0$, where PyTorch chooses the minimum-norm subgradient $0$. The indicator mask is strictly `(x.data > 0).to(grad.dtype)`, multiplied by `grad` as a `nabla` operation so it stays differentiable under `_grad_enabled = True`.
- **`amax(dim, keepdim)` (`AmaxBackward`).** Saves `(x, out)`. Both `out` and `grad` are expanded back to `input_shape` via `_expand_reduced_grad` (re-inserting dropped axes when `keepdim=False`). Every position where `x == out_exp` is a tied maximum; dividing the indicator mask by the count of ties along `dims` splits the upstream gradient evenly ($g / k$ to each of $k$ tied maxima).
- **`max(dim, keepdim)` (`MaxDimBackward`).** When `dim is None`, raises `TypeError` if `keepdim=True` (matching PyTorch 2.15) and otherwise delegates to `amax()` (splitting ties). When `dim` is an integer, `self.data.max(dim, keepdim)` returns `MaxResult(values, indices)` and `MaxDimBackward` routes 100% of `grad` to the single index in `indices` via `scatter_add_` into a zeros tensor of `input_shape` (unsqueezing `grad` and `indices` along `dim` when `not keepdim` and `ndim > 0`). When `_grad_enabled and g.requires_grad`, wrapping the result with `_ScatterAddBackward(g, dim, idx)` keeps the backward pass differentiable for higher-order derivatives.
- **`maximum(a, b)` (`MaximumBackward`) and `minimum(a, b)`.** Elementwise comparison splits ties equally: weight `a` by `(a > b) + 0.5 * (a == b)` and `b` by `(a < b) + 0.5 * (a == b)`, letting `Engine._run_topo` un-broadcast via `sum_to_size`. The given `minimum(a, b)` reuses `-maximum(-a, -b)` and inherits the same `g / 2` tie split automatically.
- **`where(condition, a, b)` (`WhereBackward`) and `masked_fill`.** `condition` is boolean and carries no gradient edge. `WhereBackward` routes `grad` to `a` where `condition` is true (`where(cond, grad, 0.0)`) and to `b` where false (`where(cond, 0.0, grad)`), returning `None` for any non-differentiable branch. Comparisons return `bool` tensors with `requires_grad=False`.

## Reference solution (Python)

```python
class AmaxBackward(Node):
    def __init__(self, x, dims, keepdim):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape
        self.dims = dims
        self.keepdim = keepdim

    def apply(self, grad):
        x, out = self.saved_tensors
        out_exp = _expand_reduced_grad(out, self.input_shape, self.dims, self.keepdim)
        g_exp = _expand_reduced_grad(grad, self.input_shape, self.dims, self.keepdim)
        mask_dd = (x.data == out_exp.data).to(grad.dtype)
        if self.dims:
            counts_dd = mask_dd.sum(dim=self.dims, keepdim=True)
        else:
            counts_dd = dd.ones(self.input_shape, dtype=grad.dtype, device=grad.device)
        weight = Tensor(mask_dd / counts_dd, requires_grad=False)
        return (g_exp * weight,)


class MaxDimBackward(Node):
    def __init__(self, x, dim, keepdim, indices_data):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape
        self.dim = dim
        self.keepdim = keepdim
        self.indices_data = indices_data

    def apply(self, grad):
        if not self.keepdim and len(self.input_shape) > 0:
            g = grad.unsqueeze(self.dim)
            idx = self.indices_data.unsqueeze(self.dim)
        else:
            g = grad
            idx = self.indices_data
        out_dd = dd.zeros(self.input_shape, dtype=grad.dtype, device=grad.device)
        out_dd.scatter_add_(self.dim, idx, g.data)
        if _grad_enabled and g.requires_grad:
            return (
                Tensor(
                    out_dd,
                    requires_grad=True,
                    grad_fn=_ScatterAddBackward(g, self.dim, idx),
                ),
            )
        return (Tensor(out_dd, requires_grad=False),)


class MaximumBackward(Node):
    def __init__(self, a, b):
        super().__init__(
            next_edges=(_make_edge(a), _make_edge(b)),
            input_metadata=(
                InputMetadata(a.shape, a.dtype, a.device),
                InputMetadata(b.shape, b.dtype, b.device),
            ),
        )
        self.save_for_backward(a, b)

    def apply(self, grad):
        a, b = self.saved_tensors
        gt = (a.data > b.data).to(grad.dtype)
        eq = (a.data == b.data).to(grad.dtype)
        lt = (a.data < b.data).to(grad.dtype)
        wa = Tensor(gt + eq * 0.5, requires_grad=False)
        wb = Tensor(lt + eq * 0.5, requires_grad=False)
        ga = grad * wa if self.next_edges[0].function is not None else None
        gb = grad * wb if self.next_edges[1].function is not None else None
        return (ga, gb)


class ReluBackward(Node):
    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.save_for_backward(x)

    def apply(self, grad):
        (x,) = self.saved_tensors
        mask = Tensor((x.data > 0).to(grad.dtype), requires_grad=False)
        return (grad * mask,)


class WhereBackward(Node):
    def __init__(self, condition_data, a, b):
        super().__init__(
            next_edges=(_make_edge(a), _make_edge(b)),
            input_metadata=(
                InputMetadata(a.shape, a.dtype, a.device),
                InputMetadata(b.shape, b.dtype, b.device),
            ),
        )
        self.condition_data = condition_data

    def apply(self, grad):
        cond = Tensor(self.condition_data, requires_grad=False)
        ga = where(cond, grad, 0.0) if self.next_edges[0].function is not None else None
        gb = where(cond, 0.0, grad) if self.next_edges[1].function is not None else None
        return (ga, gb)
```

## Common mistakes

- **Using `>= 0` instead of `> 0` in `ReluBackward`** (`relu_uses_ge_zero`): passes on non-zero inputs and fails at `x == 0`, where PyTorch returns `0.0`.
- **Not dividing by the tie count in `AmaxBackward`** (`amax_no_tie_division`): sends the full upstream gradient to every tied maximum, multiplying total gradient norm by the tie count.
- **Splitting ties in `MaxDimBackward`** (`max_dim_splits_ties`): treats `max(dim)` like `amax(dim)` instead of routing 100% of the gradient to `indices`.
- **Routing all tie gradient to `a` in `MaximumBackward`** (`maximum_routes_tie_to_a`): breaks symmetry between `a` and `b` when `a == b`, disagreeing with PyTorch's `g / 2` split.
- **Swapping branches in `WhereBackward`** (`where_swaps_branches`): sends `a`'s gradient to `b` and `b`'s gradient to `a`.
- **Computing gradients for non-grad edges in `WhereBackward`** (`where_ignores_non_grad_branch`): fails to return `None` when one branch has `requires_grad=False`.
- **Forgetting axis re-insertion in `AmaxBackward`** (`amax_forgets_keepdim_reinsert`): calls `expand` directly on `grad` when `keepdim=False`, misaligning shapes or axes.
- **Using raw `.data` math in `ReluBackward`** (`relu_raw_data_math`): returns a non-differentiable tensor under `_grad_enabled = True`.
- **Importing a forbidden library** (`uses_torch`): violates the module constraint against NumPy, PyTorch, and other autodiff libraries.

## Complexity

Every operation performs $O(N)$ elementwise or reduction work over the $N$ elements in both forward and backward passes. Saved memory is $O(N)$ for `AmaxBackward` (`self` and `out`), `MaximumBackward` (`a` and `b`), `ReluBackward` (`x`), and `WhereBackward` (`condition` boolean mask), and $O(N / d_{\text{dim}})$ for `MaxDimBackward` (only the integer `indices` tensor).

## In the wild

PyTorch 2.15 generates `AmaxBackward0`, `MaxBackward0` (for `max(dim)`), `MaxBackward1` (for scalar `max()`), `MaximumBackward0`, `ReluBackward0`, and `WhereBackward0` in `torch/csrc/autograd/generated/Functions.h`, declares `at::threshold_backward(grad_output, self, threshold)` in `ATen/ops/threshold_backward.h`, and documents its subgradient rules in the Autograd mechanics note ("Gradients for non-differentiable functions", https://docs.pytorch.org/docs/2.15/notes/autograd.html).

- **The same.** In `generated/Functions.h`, `AmaxBackward0` and `MaxBackward1` save `self_` and `result_` to split ties evenly, `MaxBackward0` saves only `indices_` to scatter into the winning index, `MaximumBackward0` saves `self_` and `other_` to split ties `0.5 / 0.5`, and `WhereBackward0` saves only `condition_`. All five follow the minimum-norm subgradient rules (`relu'(0) = 0`, even tie splits for `amax`/`maximum`).
- **Different.** In `generated/Functions.h`, `ReluBackward0` saves `result_` (the output of `relu`) rather than `self_` and calls `at::threshold_backward(grad, result, 0)`, which allows PyTorch to support in-place `relu_(x)` cleanly since `result > 0` holds the same mask as `x > 0`.
