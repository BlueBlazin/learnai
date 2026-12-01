## The idea

Indexing and `gather` are linear selection maps: every output element is a copy of one element of the input tensor `x`. Their vector-Jacobian product is therefore the adjoint scatter: start from a zero tensor of `x.shape` and add each element of the upstream gradient `grad` into the input cell that produced it.

1. **Basic slicing (`SliceBackward`).** Indices composed only of integers, slices, `None`, and `...` visit every referenced cell of `x` at most once. Writing `grad.data` into a zero tensor at `raw_index` (zero-padding all unselected positions) is exact, even on non-contiguous inputs, negative indices, stepped slices, `None` newaxes, and ellipses.
2. **Advanced indexing (`IndexBackward`).** Integer tensors, Python lists, boolean masks, multi-tensor broadcast indices, and mixed slice-plus-tensor indices can select the same cell of `x` multiple times (the canonical case is an embedding lookup `E[token_ids]` where the same token appears repeatedly in a batch). Each appearance adds a separate path in the computation graph, so backward must accumulate via `index_put_(..., accumulate=True)` (handled uniformly by `_scatter_index_add_dd`).
3. **`gather` (`GatherBackward`).** `x.gather(dim, index)` reads `x[...][index[...]][...]` along `dim`. Its exact transpose is `zeros(x.shape).scatter_add_(dim, index, grad)`, which accumulates whenever `index` repeats a coordinate along `dim`.
4. **Second-order differentiation.** Because `dd.zeros`, `index_put_`, and `scatter_add_` run on raw `dyad` buffers, `apply` must manually re-attach the adjoint node when `_grad_enabled and grad.requires_grad` are both true: `_IndexScatterBackward(grad, self.raw_index)` (whose own backward re-indexes its gradient with `grad[self.raw_index]`) for `SliceBackward` and `IndexBackward`, and `_ScatterAddBackward(grad, self.dim, self.index_data)` (whose backward gathers along `dim`) for `GatherBackward`. When `grad.requires_grad` is false, `apply` returns a non-differentiable `Tensor` so no spurious graph node is attached.

None of the three backward nodes saves the forward input tensor `x`; they store only `x.shape` and the index metadata.

## Reference solution (Python)

```python
class SliceBackward(Node):
    def __init__(self, x, raw_index):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape
        self.raw_index = raw_index

    def apply(self, grad):
        out_dd = _scatter_index_add_dd(
            self.input_shape, self.raw_index, grad.data, grad.dtype, grad.device
        )
        if _grad_enabled and grad.requires_grad:
            return (
                Tensor(
                    out_dd,
                    requires_grad=True,
                    grad_fn=_IndexScatterBackward(grad, self.raw_index),
                ),
            )
        return (Tensor(out_dd, requires_grad=False),)


class IndexBackward(Node):
    def __init__(self, x, raw_index):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape
        self.raw_index = raw_index

    def apply(self, grad):
        out_dd = _scatter_index_add_dd(
            self.input_shape, self.raw_index, grad.data, grad.dtype, grad.device
        )
        if _grad_enabled and grad.requires_grad:
            return (
                Tensor(
                    out_dd,
                    requires_grad=True,
                    grad_fn=_IndexScatterBackward(grad, self.raw_index),
                ),
            )
        return (Tensor(out_dd, requires_grad=False),)


class GatherBackward(Node):
    def __init__(self, x, dim, index_data):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape
        self.dim = dim
        self.index_data = index_data

    def apply(self, grad):
        out_dd = dd.zeros(self.input_shape, dtype=grad.dtype, device=grad.device)
        out_dd.scatter_add_(self.dim, self.index_data, grad.data)
        if _grad_enabled and grad.requires_grad:
            return (
                Tensor(
                    out_dd,
                    requires_grad=True,
                    grad_fn=_ScatterAddBackward(grad, self.dim, self.index_data),
                ),
            )
        return (Tensor(out_dd, requires_grad=False),)
```

```python
# Inside Tensor:
def __getitem__(self, index):
    raw_index = _unwrap_index(index)
    out_data = self.data[raw_index]
    if _grad_enabled and self.requires_grad:
        if _is_basic_index(raw_index):
            node = SliceBackward(self, raw_index)
        else:
            node = IndexBackward(self, raw_index)
        return Tensor(out_data, requires_grad=True, grad_fn=node)
    return Tensor(out_data, requires_grad=False)


def gather(self, dim, index):
    raw_index = index.data if isinstance(index, Tensor) else index
    out_data = self.data.gather(dim, raw_index)
    if _grad_enabled and self.requires_grad:
        norm_dim = dim % max(self.ndim, 1)
        return Tensor(
            out_data,
            requires_grad=True,
            grad_fn=GatherBackward(self, norm_dim, raw_index),
        )
    return Tensor(out_data, requires_grad=False)
```

## Common mistakes

- **Overwriting repeated indices in `IndexBackward`** (`index_overwrites_repeats`): calling `index_put_(..., accumulate=False)` passes unique-index lookups and boolean masks, then drops contributions whenever an index repeats (as in embedding lookups).
- **Using `scatter_` instead of `scatter_add_` in `GatherBackward`** (`gather_uses_scatter_not_add`): passes unique-index `gather` and silently loses gradients on repeated indices along `dim`.
- **Hardcoding `dim=0` in `GatherBackward`** (`gather_hardcodes_dim_zero`): passes `gather(0, ...)` and fails on `gather(1, ...)` or `gather(-1, ...)`.
- **Returning `grad` without zero-padding in `SliceBackward`** (`slice_returns_grad_unpadded`): breaks whenever a slice covers fewer elements than `x.shape`.
- **Dropping slice step or `None` axes in `SliceBackward`** (`slice_drops_step`): passes contiguous slices and fails on stepped slices such as `x[1:5:2, 1:4]`.
- **Dropping second-order `grad_fn` under `_grad_enabled = True`** (`index_drops_second_order_grad_fn`, `gather_drops_second_order_grad_fn`): passes every first-order `backward()` and `gradcheck`, then breaks higher-order differentiation.
- **Attaching `_ScatterAddBackward` when `grad.requires_grad` is false** (`gather_attaches_grad_fn_for_nograd_g`): checks only `_grad_enabled` without `grad.requires_grad`, attaching a backward node onto a non-differentiable upstream gradient.
- **Dropping `grad_fn` on basic slices in `Tensor.__getitem__`** (`getitem_drops_grad_fn_on_basic_slice`): makes basic slice reads non-differentiable.
- **Importing a forbidden library** (`uses_torch`): violates the module constraint against NumPy, PyTorch, and other autodiff libraries.

## Complexity

Forward basic slicing is $O(\text{ndim})$ metadata arithmetic (a zero-copy view). Forward advanced indexing and `gather` touch $O(M)$ output elements. In backward, all three nodes allocate a zero buffer of `x.shape` ($O(N)$ memory and time) and scatter $M$ upstream gradient entries in $O(M)$ time. None of the nodes retains the forward tensor `x`.

## In the wild

PyTorch 2.15 separates basic indexing into per-axis primitive nodes in `torch/csrc/autograd/generated/Functions.h`, backed by ATen backward operators and manual helpers in `torch/csrc/autograd/FunctionsManual.h`:

- **Basic indexing** records `SliceBackward0` (calling `slice_backward_wrapper` in `FunctionsManual.h` -> `at::slice_backward` in `ATen/ops/slice_backward.h`) for slices and `SelectBackward0` (calling `at::select_backward` in `ATen/ops/select_backward.h`) for integer indices. Neither saves `self_`; both store only `self_sym_sizes` and the slice/index metadata.
- **Advanced tensor and mask indexing** records `IndexBackward0`, which saves `indices_` as `std::vector<SavedVariable>` (and `self_sym_sizes`, not `self_`) and calls `index_backward(at::Tensor zeros_like_self, const torch::List<std::optional<Tensor>>& indices, const at::Tensor& grad)` in `FunctionsManual.h` (accumulating via `index_put_`).
- **`gather`** records `GatherBackward0` (saving `index_`, `self_`, `dim`, and `sparse_grad`), backed by `at::gather_backward` (`ATen/ops/gather_backward.h`), which calls `at::scatter_add` (`ATen/ops/scatter_add.h`) for dense gradients.

- **The same.** Basic slicing zero-pads without saving `x`; advanced indexing accumulates repeated indices into zeros via `index_put_`; `gather` accumulates via `scatter_add_` along `dim`; and none of `SliceBackward0`, `SelectBackward0`, or `IndexBackward0` retains `x`'s values.
- **Different.** PyTorch decomposes a multi-axis basic index like `x[1:5:2, 1:4]` into separate per-axis `SliceBackward0` / `SelectBackward0` nodes (and supports optional sparse COO gradients for `GatherBackward0` when `sparse_grad=True`), whereas Nabla groups the whole basic index tuple into one `SliceBackward` node.
