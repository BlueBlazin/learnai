## The idea

Summing over a set of axes is the linear transpose (adjoint) of broadcasting along those same axes. Its vector-Jacobian product is therefore broadcasting the upstream gradient `grad` back to the input shape:

1. **Normalize the reduced axes.** `_normalize_reduce_dims(dim, self.ndim)` converts `dim=None`, `dim=()`, a negative integer, or a tuple of axes into a sorted tuple `dims` of non-negative axis indices.
2. **Restore dropped axes before expanding.** When `keepdim=False`, those axes disappeared from `grad.shape`. Because `expand` right-aligns shapes, calling `grad.expand(input_shape)` directly either raises a shape mismatch or, when two axes share a size such as `(2, 2, 3)` reduced on `dim=1`, silently broadcasts along the wrong axis. Walking the sorted tuple `dims` in ascending order and calling `out = out.unsqueeze(d)` restores every reduced axis as size `1` in its original slot; `out.expand(input_shape)` then stretches only the reduced axes.
3. **Scale by the reduced element count for `mean`.** Each input element along the reduced axes enters `mean` with coefficient $1 / N_{\text{red}}$, where $N_{\text{red}} = \prod_{d \in \text{dims}} \text{shape}[d]$. Dividing the expanded gradient by `count` produces the exact VJP.

Because `_expand_reduced_grad` uses differentiable `nabla` `unsqueeze` and `expand`, and `MeanBackward` uses differentiable `nabla` division, neither node needs raw `.data` math and both stay differentiable for `create_graph=True`. Neither node saves the input tensor `x`, only its shape metadata.

## Reference solution (Python)

```python
def _expand_reduced_grad(grad, input_shape, dims, keepdim):
    out = grad
    if not keepdim:
        for d in dims:
            out = out.unsqueeze(d)
    return out.expand(input_shape)


class SumBackward(Node):
    def __init__(self, x, dims, keepdim):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape
        self.dims = dims
        self.keepdim = keepdim

    def apply(self, grad):
        return (_expand_reduced_grad(grad, self.input_shape, self.dims, self.keepdim),)


class MeanBackward(Node):
    def __init__(self, x, dims, keepdim, count):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape
        self.dims = dims
        self.keepdim = keepdim
        self.count = count

    def apply(self, grad):
        return (
            _expand_reduced_grad(grad, self.input_shape, self.dims, self.keepdim) / self.count,
        )
```

```python
# Inside Tensor:
def sum(self, dim=None, keepdim=False):
    if dim is None and not keepdim:
        out_data = self.data.sum()
    else:
        out_data = self.data.sum(dim=dim, keepdim=keepdim)
    if _grad_enabled and self.requires_grad:
        dims = _normalize_reduce_dims(dim, self.ndim)
        return Tensor(
            out_data,
            requires_grad=True,
            grad_fn=SumBackward(self, dims, keepdim),
        )
    return Tensor(out_data, requires_grad=False)


def mean(self, dim=None, keepdim=False):
    if dim is None and not keepdim:
        out_data = self.data.mean()
    else:
        out_data = self.data.mean(dim=dim, keepdim=keepdim)
    if _grad_enabled and self.requires_grad:
        dims = _normalize_reduce_dims(dim, self.ndim)
        count = math.prod(self.shape[d] for d in dims)
        return Tensor(
            out_data,
            requires_grad=True,
            grad_fn=MeanBackward(self, dims, keepdim, count),
        )
    return Tensor(out_data, requires_grad=False)
```

## Common mistakes

- **Skipping size-1 axis re-insertion when `keepdim=False`** (`expand_reduced_grad_skips_reinsert`): fails with a shape error on `(2, 3, 4)` and silently writes wrong values on trap shapes like `(2, 2, 3)` reduced on `dim=1` or `(3, 3)` reduced on `dim=1`.
- **Dividing by `self.numel()` in `MeanBackward`** (`mean_divides_by_numel`): passes when `dim=None` (full reduction) but scales partial-axis means like `mean(dim=1)` down by the non-reduced axes.
- **Forgetting to divide by `count` in `MeanBackward`** (`mean_forgets_divide`): makes `mean` backpropagate like `sum`.
- **Re-inserting axes even when `keepdim=True`** (`sum_ignores_keepdim_true`): adds extra singleton dimensions to an already-aligned gradient, causing `expand` to fail.
- **Using only `dims[0]` for `MeanBackward`'s count** (`mean_ignores_dim_tuple`): passes for single-axis `mean(dim=1)` and fails for multi-axis reductions like `mean(dim=(0, 2))`.
- **Treating `dim=()` as a no-op instead of reducing all axes** (`empty_tuple_dim_noop`): disagrees with PyTorch 2.15, where `sum(dim=())` and `mean(dim=())` reduce every axis.
- **Using raw `.data` math in `SumBackward`** (`sum_backward_raw_data_math`): returns a non-differentiable tensor when `_grad_enabled = True`.
- **Importing a forbidden library** (`uses_torch`): violates the module constraint against NumPy, PyTorch, and other autodiff libraries.

## Complexity

Forward `sum` and `mean` scan all $N$ input elements in $O(N)$ time and allocate $O(N / N_{\text{red}})$ output elements. In backward, `_expand_reduced_grad` performs $O(\text{ndim})$ metadata edits (`unsqueeze` + `expand` with stride `0`), allocating zero copies for `SumBackward` and $O(N)$ for `MeanBackward`'s elementwise division. Neither backward node retains the input tensor `x`.

## In the wild

PyTorch 2.15 declares `at::Tensor sum_backward(const at::Tensor& grad, at::SymIntArrayRef sizes, at::OptionalIntArrayRef opt_dims, bool keepdim)`, `Tensor mean_backward(const Tensor& grad, c10::SymIntArrayRef shape, at::OptionalIntArrayRef opt_dim, const c10::SymInt& numel, bool keepdim)`, and `at::Tensor unsqueeze_multiple(const at::Tensor& t, at::OptionalIntArrayRef opt_dim, size_t n_dims)` in `torch/csrc/autograd/FunctionsManual.h`, wired into the generated `SumBackward0`, `SumBackward1`, `MeanBackward0`, and `MeanBackward1` nodes in `torch/csrc/autograd/generated/Functions.h`.

- **The same.** Neither `SumBackward1` nor `MeanBackward1` saves the input tensor (`release_variables()` is empty in `generated/Functions.h`). When `keepdim` is false, `sum_backward` calls `unsqueeze_multiple` to re-insert the reduced axes as size-1 dimensions before calling `.expand_symint(sizes)`, and `mean_backward` divides by the reduced element count (`numel`).
- **Different.** PyTorch splits the all-axes overload (`SumBackward0`, `MeanBackward0`) from the `dim`-list overload (`SumBackward1`, `MeanBackward1`), accepts symbolic shapes (`SymIntArrayRef`) for `torch.compile`, and passes `expand_symint` directly rather than looping `unsqueeze` in Python.
