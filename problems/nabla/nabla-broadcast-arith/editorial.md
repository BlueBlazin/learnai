## The idea

Broadcasting stretches an operand along new leading axes and size-1 axes without copying data. Each element of the original tensor feeds every output position produced by that stretch, so by the multivariable chain rule, the gradient with respect to the operand is the sum of the upstream gradient across every stretched axis.

`sum_to_size(t, shape)` performs that exact inverse of broadcasting:

1. Compute `lead = t.ndim - len(shape)`. If `lead < 0`, `shape` cannot broadcast to `t.shape` (`RuntimeError`).
2. Collect all leading axes `0 .. lead - 1` plus every trailing axis `lead + i` where `shape[i] == 1` and `t.shape[lead + i] != 1`. Any axis where `shape[i] != t.shape[lead + i]` and `shape[i] != 1` is incompatible (`RuntimeError`).
3. Sum `t.data` over those axes with `keepdim=True` so size-1 axes are preserved, then reshape to `shape` to drop the leading size-1 axes when `lead > 0`.

Putting `sum_to_size` once inside `Engine._run_topo` against `node.input_metadata[i].shape` decouples every backward formula from broadcasting: `AddBackward`, `MulBackward`, `SubBackward`, `DivBackward`, and all future binary operations return elementwise gradients at the broadcast shape and let the engine reduce them centrally.

Making `sum_to_size` differentiable via `SumToSizeBackward` prepares the engine for higher-order differentiation (`create_graph=True` in `nabla-internals`): when `sum_to_size` runs during a backward pass with gradient recording enabled, the gradient of a sum-reduction is an expansion back to the input shape, written here via `grad + zeros(self.input_shape, ...)` so it stays differentiable with only operations already in the library.

For elementwise arithmetic, the vector-Jacobian products are:

- $y = -x$: $\frac{\partial L}{\partial x} = -g$.
- $y = a - b$: $\frac{\partial L}{\partial a} = g$, $\frac{\partial L}{\partial b} = -g$.
- $y = a / b$: $\frac{\partial L}{\partial a} = g / b$, $\frac{\partial L}{\partial b} = -g \cdot (a / b) / b = -g \cdot a / b^2$.

Writing `-grad * (a / b) / b` avoids squaring very large denominators in a single intermediate `b * b` while staying algebraically equivalent to `-grad * a / (b * b)`.

## Reference solution (Python)

```python
# Inside Engine._run_topo:
if i < len(node.input_metadata):
    expected = node.input_metadata[i].shape
    if g_in.shape != expected:
        g_in = sum_to_size(g_in, expected)  # nabla-broadcast-arith
```

```python
class SumToSizeBackward(Node):
    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape

    def apply(self, grad):
        if self.next_edges[0].function is None:
            return (None,)
        if grad.shape == self.input_shape:
            return (grad,)
        return (grad + zeros(self.input_shape, dtype=grad.dtype, device=grad.device),)


def sum_to_size(t, shape):
    shape = tuple(shape)
    if t.shape == shape:
        return t
    lead = t.ndim - len(shape)
    if lead < 0:
        raise RuntimeError(f"size {list(shape)} is not expandable to size {list(t.shape)}")
    reduce_dims = list(range(lead))
    for i, (s_target, s_cur) in enumerate(zip(shape, t.shape[lead:])):
        if s_target == 1 and s_cur != 1:
            reduce_dims.append(lead + i)
        elif s_target != s_cur:
            raise RuntimeError(f"size {list(shape)} is not expandable to size {list(t.shape)}")
    out_data = t.data
    if reduce_dims:
        out_data = out_data.sum(dim=tuple(reduce_dims), keepdim=True)
    if out_data.shape != shape:
        out_data = out_data.reshape(shape)
    if _grad_enabled and t.requires_grad:
        return Tensor(out_data, requires_grad=True, grad_fn=SumToSizeBackward(t))
    return Tensor(out_data, requires_grad=False)
```

```python
class NegBackward(Node):
    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )

    def apply(self, grad):
        return (-grad,)


class SubBackward(Node):
    def __init__(self, a, b):
        super().__init__(
            next_edges=(_make_edge(a), _make_edge(b)),
            input_metadata=(
                InputMetadata(a.shape, a.dtype, a.device),
                InputMetadata(b.shape, b.dtype, b.device),
            ),
        )

    def apply(self, grad):
        ga = grad if self.next_edges[0].function is not None else None
        gb = -grad if self.next_edges[1].function is not None else None
        return (ga, gb)


class DivBackward(Node):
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
        ga = grad / b if self.next_edges[0].function is not None else None
        gb = -grad * (a / b) / b if self.next_edges[1].function is not None else None
        return (ga, gb)
```

## Common mistakes

- **Forgetting `sum_to_size` in `Engine._run_topo`** (`forgets_engine_sum_to_size`): leaves broadcast operands (such as a `(3,)` bias added to `(2, 3)`) with gradients of the wrong shape.
- **Dropping size-1 axes in `sum_to_size`** (`drops_size_one_dims`): summing with `keepdim=False` without restoring size-1 axes collapses `(2, 1, 3)` into `(2, 3)`.
- **Wrong sign on the right operand of subtraction** (`sub_wrong_sign_on_b`): returning `(grad, grad)` instead of `(grad, -grad)` flips the sign of `b.grad`.
- **Returning `+grad` in `NegBackward`** (`neg_returns_positive`): drops the negation sign on `-x`.
- **Wrong sign on the denominator of division** (`div_wrong_sign_on_b`): returning `+grad * (a / b) / b` instead of `-grad * (a / b) / b` breaks `x / x` (giving `2 / x` instead of `0`).
- **Missing `b * b` in `DivBackward`** (`div_missing_b_squared`): dividing by `b` once (`-grad * a / b`) instead of twice (`-grad * (a / b) / b`) scales the denominator gradient incorrectly.
- **Using raw `.data` math in `DivBackward`** (`div_raw_data_not_differentiable`): wrapping `dd.Tensor` arithmetic in `Tensor(..., requires_grad=False)` breaks differentiability under `_grad_enabled = True` (and would break `create_graph=True` later).
- **Not expanding in `SumToSizeBackward`** (`sum_to_size_backward_no_expand`): returning `grad` unchanged gives the wrong shape when differentiating through `sum_to_size`.
- **Importing a forbidden library** (`uses_torch`): violates the module constraint against NumPy, PyTorch, and other autodiff libraries.

## Complexity

`sum_to_size` inspects $O(\text{ndim})$ axes and performs one reduction pass over the $N$ elements of the broadcast gradient tensor: $O(N)$ time and $O(\text{numel}(\text{shape}))$ output memory. Each of `neg`, `sub`, and `div` runs $O(N)$ elementwise work in both forward and backward passes.

## In the wild

PyTorch implements central un-broadcasting in `aten/src/ATen/ExpandUtils.h` (`at::_sum_to` and `at::sum_to`) and calls it from the autograd engine via `InputMetadata::maybe_reduce` and `InputMetadata::reduce_grad` (`torch/csrc/autograd/input_metadata.h` and `torch/csrc/autograd/input_metadata.cpp`).

- **The same.** `at::_sum_to` computes `leading_dims = sizes.size() - shape.size()`, pushes `0 .. leading_dims - 1` and every trailing axis where `shape[i - leading_dims] == 1 && sizes[i] != 1` into `reduce_dims`, calls `tensor.sum(reduce_dims, /*keepdim=*/true)`, and calls `view(shape)` when `leading_dims > 0`. And PyTorch's `DivBackward0` computes `-grad * ((self / other) / other)` in differentiable ATen ops so higher-order gradients work automatically.
- **Different.** PyTorch's `at::_sum_to` returns a zero-copy `view(shape)` (rather than copying) when `always_return_non_view` is false, handles symbolic shapes (`SymIntArrayRef`) for `torch.compile`, and `Tensor.sum_to_size` decomposes through `sum` and `view` (yielding `ViewBackward0` / `SumBackward0` in the graph) rather than a dedicated `SumToSizeBackward` node.
