## The idea

Shape and broadcast operations move or replicate references to existing elements without changing their numeric values. Their Jacobians are therefore pure permutation or replication matrices, whose transposes (VJPs) are pure shape operations:

- **`ViewBackward` (`reshape`, `view`, `squeeze`, `unsqueeze`, `flatten`).** All five operations keep the same elements in the same logical row-major order. Their backward simply calls `grad.reshape(self.input_shape)` (using `reshape` rather than `view` so non-contiguous upstream gradients never crash).
- **`PermuteBackward` (`permute`, `transpose`, `T`, `mT`).** If output axis `k` came from input axis `dims[k]`, then the inverse permutation `inv` satisfies `inv[dims[k]] = k` for every `k`. Calling `grad.permute(self.inv_dims)` restores every axis to its original position, including on non-involution 3-D and 4-D cyclic permutations such as `(2, 0, 1)` (whose inverse is `(1, 2, 0)`).
- **`ExpandBackward` (`expand`).** Forward `expand` broadcasts a tensor across new leading axes and stretched size-1 axes. Because each input entry feeds every broadcast copy, backward calls `sum_to_size(grad, self.input_shape)` to sum gradients across all broadcast axes.

None of the three backward nodes needs to save the input tensor `x` itself (only `x.shape` or `inv_dims`), saving memory during training, and all three use differentiable `nabla` operations so higher-order derivatives (`create_graph=True` in `nabla-internals`) work with zero changes.

## Reference solution (Python)

```python
class ViewBackward(Node):
    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape

    def apply(self, grad):
        return (grad.reshape(self.input_shape),)


class PermuteBackward(Node):
    def __init__(self, x, dims):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        inv = [0] * len(dims)
        for new_axis, old_axis in enumerate(dims):
            inv[old_axis] = new_axis
        self.inv_dims = tuple(inv)

    def apply(self, grad):
        return (grad.permute(self.inv_dims),)


class ExpandBackward(Node):
    def __init__(self, x):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.input_shape = x.shape

    def apply(self, grad):
        return (sum_to_size(grad, self.input_shape),)
```

```python
# Inside Tensor:
def reshape(self, *shape):
    out_data = self.data.reshape(*shape)
    if _grad_enabled and self.requires_grad:
        return Tensor(out_data, requires_grad=True, grad_fn=ViewBackward(self))
    return Tensor(out_data, requires_grad=False)


def view(self, *shape):
    out_data = self.data.view(*shape)
    if _grad_enabled and self.requires_grad:
        return Tensor(out_data, requires_grad=True, grad_fn=ViewBackward(self))
    return Tensor(out_data, requires_grad=False)


def permute(self, *dims):
    out_data = self.data.permute(*dims)
    if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
        dims = tuple(dims[0])
    if _grad_enabled and self.requires_grad:
        norm = tuple(d % self.ndim for d in dims) if self.ndim else ()
        return Tensor(out_data, requires_grad=True, grad_fn=PermuteBackward(self, norm))
    return Tensor(out_data, requires_grad=False)


def transpose(self, dim0, dim1):
    if self.ndim == 0:
        self.data.transpose(dim0, dim1)
        return self.reshape(())
    d0 = dim0 % self.ndim
    d1 = dim1 % self.ndim
    dims = list(range(self.ndim))
    dims[d0], dims[d1] = dims[d1], dims[d0]
    return self.permute(dims)


def squeeze(self, dim=None):
    out_data = self.data.squeeze(dim)
    if _grad_enabled and self.requires_grad:
        return Tensor(out_data, requires_grad=True, grad_fn=ViewBackward(self))
    return Tensor(out_data, requires_grad=False)


def unsqueeze(self, dim):
    out_data = self.data.unsqueeze(dim)
    if _grad_enabled and self.requires_grad:
        return Tensor(out_data, requires_grad=True, grad_fn=ViewBackward(self))
    return Tensor(out_data, requires_grad=False)


def expand(self, *sizes):
    out_data = self.data.expand(*sizes)
    if _grad_enabled and self.requires_grad:
        return Tensor(out_data, requires_grad=True, grad_fn=ExpandBackward(self))
    return Tensor(out_data, requires_grad=False)
```

## Common mistakes

- **Applying `dims` instead of its inverse in `PermuteBackward`** (`permute_applies_forward_dims`): passes on every 2-D transpose (which is an involution) and fails immediately on a 3-D cyclic permutation like `(2, 0, 1)`.
- **Slicing or reshaping instead of summing in `ExpandBackward`** (`expand_backward_slices_not_sums`): drops gradient contributions from every repeated copy of a broadcast element.
- **Using raw `grad.data.reshape` in `ViewBackward`** (`view_backward_raw_data_reshape`): breaks differentiability when `_grad_enabled = True`, preventing higher-order differentiation through reshapes.
- **Calling `grad.view` instead of `grad.reshape` in `ViewBackward`** (`view_backward_uses_view_not_reshape`): passes on contiguous upstream gradients but raises `RuntimeError` when a downstream transpose or permute sends a non-contiguous gradient into `ViewBackward`.
- **Calling `self.data.view` inside `Tensor.reshape`** (`reshape_calls_view`): passes on contiguous inputs but raises `RuntimeError` on non-contiguous transposed tensors.
- **Forgetting to attach backward nodes on `transpose`, `squeeze`, `unsqueeze`, or `expand`** (`transpose_drops_grad`, `squeeze_drops_grad`, `unsqueeze_drops_grad`, `expand_drops_grad`): detaches the output tensor from the computation graph so upstream leaves receive `None`.
- **Importing a forbidden library** (`uses_torch`): violates the module constraint against NumPy, PyTorch, and other autodiff libraries.

## Complexity

`view`, `permute`, `transpose`, `squeeze`, `unsqueeze`, and `expand` are $O(\text{ndim})$ metadata edits in the forward pass with zero data copies. `reshape` is $O(\text{ndim})$ when a view exists and $O(N)$ when a copy is required. In backward, `ViewBackward` and `PermuteBackward` are $O(\text{ndim})$ (or $O(N)$ if `reshape` must copy a non-contiguous gradient), and `ExpandBackward` is $O(N)$ via `sum_to_size`. None of the three nodes saves input tensor buffers.

## In the wild

PyTorch 2.15 implements these backward nodes in `torch/csrc/autograd/generated/Functions.h` (`ViewBackward0`, `UnsafeViewBackward0`, `PermuteBackward0`, `TransposeBackward0`, `SqueezeBackward1`, `UnsqueezeBackward0`, `ExpandBackward0`) and declares `at::Tensor permute_backwards(const at::Tensor& grad, at::IntArrayRef fwd_dims)` in `torch/csrc/autograd/FunctionsManual.h`.

- **The same.** None of `ViewBackward0`, `PermuteBackward0`, or `ExpandBackward0` saves input tensor buffers (`release_variables()` is empty in `generated/Functions.h`). `permute_backwards` constructs the inverse permutation from `fwd_dims` and calls `grad.permute(inv_dims)`, and `ExpandBackward0` reduces `grad` back to the input shape via `sum_to`.
- **Different.** PyTorch distinguishes view-preserving `reshape` (`ViewBackward0`) from copying `reshape` on non-contiguous inputs (`UnsafeViewBackward0`, which inherits from `TraceableFunction` rather than plain `Node` because the output no longer aliases input storage), and gives `transpose`, `squeeze`, and `unsqueeze` their own generated `Node` subclasses instead of routing them through `PermuteBackward` and `ViewBackward`.
