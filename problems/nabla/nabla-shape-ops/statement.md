After this lesson your engine differentiates shape and broadcasting operations (`reshape`, `view`, `permute`, `transpose`, `squeeze`, `unsqueeze`, and `expand`), along with the forwarding helpers `flatten`, `T`, and `mT`. This is the first lesson of the shape, reductions, and selection group.

## What is already in your file

Your file already defines `Node`, `AccumulateGrad`, `_make_edge`, `_grad_enabled`, `Engine._run_topo`, `sum_to_size`, `Tensor` (arithmetic, powers, `exp`, `log`, `sqrt`, `backward`), `gradcheck`, and the `dyad` shape methods (`self.data.reshape`, `.view`, `.permute`, `.transpose`, `.squeeze`, `.unsqueeze`, `.expand`, `.flatten`).

This lesson also provides three helpers on `Tensor` (already complete in your file): `flatten(start_dim=0, end_dim=-1)` (attaching `ViewBackward`), `T` (reversing all axes via `permute` when `ndim >= 2`, else returning `self`), and `mT` (swapping the last two axes via `transpose(-2, -1)`, returning `self` for 0-D, and raising `RuntimeError` for 1-D).

Search the file for `# ---- nabla-shape-ops ----`: your stubs sit in two places (`Tensor` methods `reshape`, `view`, `permute`, `transpose`, `squeeze`, `unsqueeze`, `expand`, and the three backward nodes `ViewBackward`, `PermuteBackward`, `ExpandBackward`).

## Mental model

Shape operations never compute new numeric values; they only re-index or repeat existing elements. Every shape operation therefore has a pure-shape inverse as its vector-Jacobian product (VJP):

| forward | backward node | VJP (in differentiable `nabla` ops) | why |
|---|---|---|---|
| `reshape`, `view`, `squeeze`, `unsqueeze`, `flatten` | `ViewBackward` | `grad.reshape(x.shape)` | elements stay in row-major logical order; restoring `x.shape` maps each gradient back to its source cell |
| `permute(dims)`, `transpose(d0, d1)` | `PermuteBackward` | `grad.permute(inv_dims)` | `inv_dims[old_axis] = new_axis` undoes the axis permutation |
| `expand(*sizes)` | `ExpandBackward` | `sum_to_size(grad, x.shape)` | broadcasting duplicates elements across axes, so backward sums gradients back over every expanded axis |

Two traps come up immediately in real autograd engines:

1. **Non-involution permutations.** Swapping two axes (`transpose`) is its own inverse, so applying `dims` twice happens to pass on every 2-D matrix. On a 3-D cyclic permutation such as `dims = (2, 0, 1)`, applying `(2, 0, 1)` again yields `(1, 2, 0)` instead of restoring `(0, 1, 2)`. `PermuteBackward` must compute the inverse permutation `inv_dims` satisfying `inv_dims[old_axis] = new_axis` (equivalently `argsort(dims)`).
2. **`view` versus `reshape` on non-contiguous inputs.** `Tensor.view` delegates to `self.data.view(*shape)`, which raises `RuntimeError` when the tensor's strides cannot represent `shape` without copying (for example after `transpose`). `Tensor.reshape` delegates to `self.data.reshape(*shape)`, which returns a view when possible and copies otherwise. Both attach `ViewBackward`, and `ViewBackward.apply` calls `grad.reshape(self.input_shape)` (not `.view`) because an upstream gradient may itself be non-contiguous.

> [!CHECK Suppose `x` has shape `(2, 3, 4)` and `y = x.permute(2, 0, 1)` has shape `(4, 2, 3)`. What permutation must `PermuteBackward` apply to an upstream gradient `g` of shape `(4, 2, 3)` to recover `x.grad` of shape `(2, 3, 4)`? What happens if you apply `(2, 0, 1)` a second time?]
> `PermuteBackward` must apply `(1, 2, 0)`: old axis `0` moved to position `1`, old axis `1` moved to position `2`, and old axis `2` moved to position `0`, so `(4, 2, 3)` maps back to `(2, 3, 4)`. Applying `(2, 0, 1)` again gives shape `(3, 4, 2)` instead of `(2, 3, 4)`.

## Specification

Write `ViewBackward`, `PermuteBackward`, `ExpandBackward`, and the seven `Tensor` methods `reshape`, `view`, `permute`, `transpose`, `squeeze`, `unsqueeze`, `expand`.

```python
class Tensor:
    def reshape(self, *shape): ...
    def view(self, *shape): ...
    def permute(self, *dims): ...
    def transpose(self, dim0, dim1): ...
    def squeeze(self, dim=None): ...
    def unsqueeze(self, dim): ...
    def expand(self, *sizes): ...

class ViewBackward(Node):
    def __init__(self, x): ...
    def apply(self, grad): ...

class PermuteBackward(Node):
    def __init__(self, x, dims): ...
    def apply(self, grad): ...

class ExpandBackward(Node):
    def __init__(self, x): ...
    def apply(self, grad): ...
```

### Forward methods on `Tensor`

Every method below propagates gradients only when `_grad_enabled and self.requires_grad`; otherwise it returns `Tensor(out_data, requires_grad=False)`.

- **`reshape(*shape)`**: computes `self.data.reshape(*shape)` (accepts a single tuple/list or unpacked ints, including `-1`, and copies if non-contiguous). Attaches `ViewBackward(self)`.
- **`view(*shape)`**: computes `self.data.view(*shape)` (raises `RuntimeError` if `shape` is incompatible with `self.data`'s strides). Attaches `ViewBackward(self)`.
- **`permute(*dims)`**: accepts either unpacked axes `x.permute(2, 0, 1)` or a single tuple/list `x.permute((2, 0, 1))`, including negative axes and `()` for 0-D tensors. Delegates to `self.data.permute` (forwarding `*dims` before unwrapping, or passing the tuple `dims`, so `s.permute(())` works on 0-D tensors) and attaches `PermuteBackward(self, norm)` where `norm` is the tuple of normalized non-negative axes (`()` for 0-D).
- **`transpose(dim0, dim1)`**: swaps axes `dim0` and `dim1` (supporting negative axes). For 0-D tensors, validates with `self.data.transpose(dim0, dim1)` (accepting `0` and `-1`, raising `IndexError` otherwise) and returns `self.reshape(())`. For rank $\ge 1$, delegates to `self.permute(dims)` with `dim0` and `dim1` swapped so it records `PermuteBackward`.
- **`squeeze(dim=None)`**: calls `self.data.squeeze(dim)`. Removes all size-1 axes when `dim is None`, or removes `dim` if its size is 1 (supporting negative `dim`; squeezing an axis whose size is not 1 is a no-op, matching PyTorch). Attaches `ViewBackward(self)`.
- **`unsqueeze(dim)`**: calls `self.data.unsqueeze(dim)` (inserts a size-1 axis at `dim`, supporting negative indices in `[-(ndim + 1), ndim]`). Attaches `ViewBackward(self)`.
- **`expand(*sizes)`**: calls `self.data.expand(*sizes)` (supporting `-1` to keep an existing size and new leading axes). Attaches `ExpandBackward(self)`.

### Backward nodes

All three nodes record `next_edges=(_make_edge(x),)` and `input_metadata=(InputMetadata(x.shape, x.dtype, x.device),)`.

- **`ViewBackward(x)`**: stores `self.input_shape = x.shape`. `apply(grad)` returns `(grad.reshape(self.input_shape),)`.
- **`PermuteBackward(x, dims)`**: computes the inverse permutation `inv_dims` where `inv_dims[old_axis] = new_axis` for each `(new_axis, old_axis)` in `enumerate(dims)`. `apply(grad)` returns `(grad.permute(self.inv_dims),)`.
- **`ExpandBackward(x)`**: stores `self.input_shape = x.shape`. `apply(grad)` returns `(sum_to_size(grad, self.input_shape),)`.

## Example

This is the first lesson in the group, so we trace both core mechanisms in full.

### Part 1: 3-D cyclic `permute(2, 0, 1)`

Let `x = [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]` of shape `(1, 2, 3)` (`dd.float64`, `requires_grad=True`), and seed `g = [[[10.0, 20.0]], [[30.0, 40.0]], [[50.0, 60.0]]]` of shape `(3, 1, 2)`.

1. **Forward permutation.** `p = x.permute(2, 0, 1)` reorders axes `(0, 1, 2)` to `(2, 0, 1)`, producing shape `(3, 1, 2)` with values `[[[1.0, 4.0]], [[2.0, 5.0]], [[3.0, 6.0]]]`.
2. **Invert the permutation.** Each old axis landed at a new position: `old 2 -> pos 0`, `old 0 -> pos 1`, `old 1 -> pos 2`. Placing `new_axis` at index `old_axis` gives `inv_dims = (1, 2, 0)`.
3. **Permute the upstream gradient.** `g.permute(1, 2, 0)` maps shape `(3, 1, 2)` back to `(1, 2, 3)`: `x.grad = [[[10.0, 30.0, 50.0], [20.0, 40.0, 60.0]]]`. Notice element `2.0` moved from `(0, 0, 1)` to `(1, 0, 0)`, where `g[1, 0, 0] = 30.0`, and `x.grad[0, 0, 1] = 30.0`.

### Part 2: `expand` and `sum_to_size`

Let `v = [[1.0], [2.0], [3.0]]` of shape `(3, 1)` (`dd.float64`, `requires_grad=True`), `e = v.expand(2, 3, 2)`, and seed `g = [[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], [[2.0, 1.0], [4.0, 3.0], [6.0, 5.0]]]` of shape `(2, 3, 2)`.

1. **Forward broadcast.** `e` adds a leading axis of size `2` and stretches axis `2` from `1` to `2`.
2. **Sum across expanded axes.** `ExpandBackward.apply(g)` calls `sum_to_size(g, (3, 1))`, summing axis `0` (dropped) and axis `2` (kept as size `1`): row 0 gets `(1 + 2) + (2 + 1) = 6.0`, row 1 gets `(3 + 4) + (4 + 3) = 14.0`, row 2 gets `(5 + 6) + (6 + 5) = 22.0`, yielding `v.grad = [[6.0], [14.0], [22.0]]`.

## Constraints

- Forward outputs and gradients are compared against PyTorch 2.15 in float64 (`rtol=1e-9, atol=1e-9`) and float32 (`rtol=1e-5, atol=1e-6`), and verified with `gradcheck` in float64.
- Calling `apply(grad)` on `ViewBackward`, `PermuteBackward`, and `ExpandBackward` with `_grad_enabled = True` and a differentiable `grad` must return a `Tensor` with `requires_grad=True` and `grad_fn is not None`.
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

Multi-head attention splits and merges heads with `reshape` and `transpose`, KV caching and grouped-query attention repeat heads with `unsqueeze` and `expand`, and batched linear layers rely on `mT` and `flatten`. Because every shape backward is itself a shape operation (or `sum_to_size`), gradients flow through arbitrary layout changes with zero extra math kernels.
