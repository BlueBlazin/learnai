After this lesson your engine differentiates `sum` and `mean` reductions over all axes, a single axis, or a tuple of axes, with both `keepdim=False` and `keepdim=True`. This is the second lesson of the shape, reductions, and selection group.

## What is already in your file

Your file already defines `Node`, `_make_edge`, `_grad_enabled`, `Tensor` (arithmetic, `unsqueeze`, `expand`, `reshape`, `backward`), `gradcheck`, and `dyad`'s `self.data.sum` and `self.data.mean`.

This lesson also provides one helper (already complete in your file): `_normalize_reduce_dims(dim, ndim)`, which validates `dim` (`None`, `int`, or tuple/list of ints, including negative indices and duplicate checks) and returns a sorted tuple of non-negative axes to reduce. Matching PyTorch 2.15, both `dim=None` and an empty tuple `dim=()` reduce all axes (`tuple(range(ndim))`).

Search the file for `# ---- nabla-sum-mean ----`: your stubs sit in two places (`Tensor.sum` and `Tensor.mean`, and `_expand_reduced_grad`, `SumBackward`, `MeanBackward`).

## Mental model

A reduction is broadcasting run in reverse, so its backward pass is broadcasting run forward:

- Every element along a reduced axis contributed equally (with weight `1`) to the same output cell in `sum`, so `SumBackward` broadcasts the upstream gradient `grad` back to `input_shape`.
- In `mean`, every element along the reduced axes contributed with weight `1 / count`, where `count` is the product of the sizes of the **reduced axes only** (not `x.numel()` when reducing a subset of axes). `MeanBackward` therefore broadcasts `grad` back to `input_shape` and divides by `count`.

The subtle bug occurs whenever `keepdim=False`. Because `expand` aligns shapes from the right, calling `grad.expand(input_shape)` directly on a reduced gradient puts values on the wrong axes (or fails with a shape error). When two axes happen to share a size, naive right-aligned `expand` does not even raise an error: it silently broadcasts along the wrong axis and produces the wrong gradient.

![Forward sum(dim=1, keepdim=False) drops axis 1 from (2, 3, 4) to (2, 4); backward re-inserts axis 1 before expanding back to (2, 3, 4).](assets/sum-backward-expand.svg)

To broadcast along the exact axes that were reduced, `_expand_reduced_grad(grad, input_shape, dims, keepdim)` re-inserts a size-1 axis at every index `d` in the sorted tuple `dims` (via `out = out.unsqueeze(d)` in ascending order, or an equivalent `reshape`) when `not keepdim`, and then calls `out.expand(input_shape)`. Because `unsqueeze`, `expand`, and `/` are differentiable `nabla` operations, both `SumBackward` and `MeanBackward` remain differentiable under `_grad_enabled = True`.

> [!CHECK Suppose `x` has shape `(2, 2, 3)` and `y = x.sum(dim=1, keepdim=False)` has shape `(2, 3)` with upstream gradient `g = [[1, 2, 3], [10, 20, 30]]`. Compare `g.expand(2, 2, 3)` against `g.unsqueeze(1).expand(2, 2, 3)`: why does the first one succeed without raising an error yet give the wrong gradient?]
> `g.expand(2, 2, 3)` aligns `(2, 3)` on the right, treating it as `(1, 2, 3)` and repeating across axis `0`: both slices `out[0]` and `out[1]` get `[[1, 2, 3], [10, 20, 30]]`. Re-inserting axis `1` first gives `(2, 1, 3)` and expands across axis `1`, so `out[0]` is `[[1, 2, 3], [1, 2, 3]]` and `out[1]` is `[[10, 20, 30], [10, 20, 30]]`.

## Specification

Write `_expand_reduced_grad`, `SumBackward`, `MeanBackward`, `Tensor.sum`, and `Tensor.mean`.

```python
class Tensor:
    def sum(self, dim=None, keepdim=False): ...
    def mean(self, dim=None, keepdim=False): ...

def _expand_reduced_grad(grad, input_shape, dims, keepdim): ...

class SumBackward(Node):
    def __init__(self, x, dims, keepdim): ...
    def apply(self, grad): ...

class MeanBackward(Node):
    def __init__(self, x, dims, keepdim, count): ...
    def apply(self, grad): ...
```

### Shared helper `_expand_reduced_grad`

- **`_expand_reduced_grad(grad, input_shape, dims, keepdim)`**: keep this exact name and signature, because later lessons (`nabla-max-relu-where` and `nabla-nonlinear-losses`) call it directly.
  - `dims` is a sorted tuple of non-negative reduced axis indices.
  - When `keepdim` is `False`, re-inserts a size-1 axis at each reduced index in `dims` (in ascending order) using differentiable `nabla` shape operations, then broadcasts the result to `input_shape`.
  - When `keepdim` is `True`, `grad` already retains size-1 axes at every reduced position, so it broadcasts `grad` directly to `input_shape`.

### Forward methods on `Tensor`

Both methods delegate the numerical reduction to `self.data` (supporting all-axis reduction when `dim` is `None` or `()`, single-axis reduction, and tuple/list of axes with negative indices) and record a backward node only when `_grad_enabled` and `self.requires_grad` are both true; otherwise they return a non-differentiable `Tensor` (`requires_grad=False`).

- **`Tensor.sum(dim=None, keepdim=False)`**: computes the elementwise sum over the requested axes. When recording gradients, normalizes the reduced axes with `_normalize_reduce_dims(dim, self.ndim)` and attaches `SumBackward(self, dims, keepdim)`.
- **`Tensor.mean(dim=None, keepdim=False)`**: computes the arithmetic mean over the requested axes. When recording gradients, normalizes the reduced axes with `_normalize_reduce_dims(dim, self.ndim)`, computes `count` as the product of the sizes of the reduced axes only (`1` when `dims` is empty on a 0-D tensor — you may import stdlib `math` or multiply in a loop), and attaches `MeanBackward(self, dims, keepdim, count)`.

### Backward nodes

Both nodes record a single input edge and `InputMetadata(x.shape, x.dtype, x.device)` for `x`, without saving the input tensor `x` itself (storing only `input_shape`, `dims`, `keepdim`, and `count` for `MeanBackward`).

- **`SumBackward(x, dims, keepdim)`**: `apply(grad)` expands the upstream gradient back to `input_shape` along the reduced axes via `_expand_reduced_grad` and returns it as a 1-tuple.
- **`MeanBackward(x, dims, keepdim, count)`**: `apply(grad)` expands the upstream gradient back to `input_shape` via `_expand_reduced_grad` and scales by $1 / \text{count}$ using differentiable `nabla` arithmetic, returning a 1-tuple.

## Example (faded)

Let `x` have shape `(2, 3, 4)` (`dd.float64`, `requires_grad=True`):

```python
x = [
    [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]],
    [[2.0, 4.0, 6.0, 8.0], [1.0, 3.0, 5.0, 7.0], [0.0, 2.0, 4.0, 6.0]],
]
```

1. **Sum forward and backward.** `s = x.sum(dim=1, keepdim=False)` reduces axis `1` (size `3`) to shape `(2, 4)`: `[[15.0, 18.0, 21.0, 24.0], [3.0, 9.0, 15.0, 21.0]]`. With seed `g = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]`, `_expand_reduced_grad` unsqueezes axis `1` to shape `(2, 1, 4)` and expands to `(2, 3, 4)`, repeating `[1.0, 2.0, 3.0, 4.0]` three times in slice `0` and `[5.0, 6.0, 7.0, 8.0]` three times in slice `1`.
2. **Mean backward (your turn).** For `m = x.mean(dim=1, keepdim=False)` with seed `g_m = [[3.0, 6.0, 9.0, 12.0], [15.0, 18.0, 21.0, 24.0]]`, compute `count` over the reduced axis only (`count = 3`, not `24`), expand `g_m` back to `(2, 3, 4)`, and divide by `count`. Verify that `x.grad` matches step 1 above and passes `gradcheck`.

## Constraints

- Forward outputs and gradients are compared against PyTorch 2.15 in float64 (`rtol=1e-9, atol=1e-9`) and float32 (`rtol=1e-5, atol=1e-6`), and verified with `gradcheck` in float64.
- Calling `apply(grad)` on `SumBackward` and `MeanBackward` (and calling `_expand_reduced_grad`) with `_grad_enabled = True` and a differentiable `grad` must return a `Tensor` with `requires_grad=True` and `grad_fn is not None`.
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

Every loss function ends in a `sum` or `mean` reduction, and normalization layers (LayerNorm, RMSNorm, BatchNorm) compute means over feature or batch axes inside the graph. Getting `keepdim=False` axis re-insertion and reduced-axis counts right guarantees gradients flow back to the exact elements that entered each reduction.
