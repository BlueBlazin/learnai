After this lesson your engine differentiates basic slicing and integer indexing (`Tensor.__getitem__`), advanced integer-tensor, list, and boolean-mask indexing (including repeated indices for embedding lookups), and `Tensor.gather` (plus the provided `Tensor.index_select`). This is the second lesson of the matrix products, indexing, and multi-output nodes group.

## What is already in your file

Your file already defines `Node`, `InputMetadata`, `_make_edge`, `_grad_enabled`, `_ScatterAddBackward(src, dim, index_data)` (from the previous selection lesson), `Tensor`, `gradcheck`, and `dyad`'s indexing, `dd.zeros`, `gather`, `index_put_`, and `scatter_add_`.

This lesson also provides five helpers (already complete in your file):

- `_unwrap_index(index)`: replaces any `nabla.Tensor` inside an index (bare, tuple, or list) with its underlying `dd.Tensor`.
- `_is_basic_index(raw_index)`: returns `True` when `raw_index` uses only integers (including 0-D `int64` tensors), slices, `None`, and `...`, and `False` when it contains integer tensors, lists, or boolean masks.
- `_scatter_index_add_dd(target_shape, raw_index, grad_data, dtype, device)`: allocates a zero `dd.Tensor` of `target_shape` and scatters `grad_data` at `raw_index` (direct slice write for basic indices, `index_put_(..., accumulate=True)` for advanced and mixed basic-plus-advanced indices).
- `_IndexScatterBackward(grad_src, raw_index)`: reverse of zero-padded index scatter (re-indexes its upstream gradient at `raw_index`), keeping `SliceBackward` and `IndexBackward` differentiable for double backward.
- `Tensor.index_select(self, dim, index)`: selects whole slices along `dim` by delegating to `self[...]`.

Search the file for `# ---- nabla-indexing ----`: your stubs sit in two places (`Tensor.__getitem__` and `Tensor.gather`, and `SliceBackward`, `IndexBackward`, `GatherBackward`).

## Mental model

Reading elements from a tensor `x` is a linear map that picks cells out of `x` and places them into the output `y`. Its vector-Jacobian product is the transpose of a read: scatter the upstream gradient `grad` back into a zero tensor of shape `x.shape`.

The crucial distinction is whether a single cell of `x` can appear **more than once** in `y`:

| forward read | backward node | backward write | repeated source cells? |
|---|---|---|---|
| basic index (`int`, `slice`, `None`, `...`) | `SliceBackward` | zero-pad into `x.shape` (`gx[raw_index] = grad`) | never (every output cell maps to a distinct source cell) |
| integer tensor / list / bool mask index | `IndexBackward` | accumulating scatter (`index_put_(..., accumulate=True)`) | yes (e.g. embedding lookup `E[[0, 2, 0]]` reads row `0` twice) |
| `x.gather(dim, index)` | `GatherBackward` | accumulating `scatter_add_(dim, index, grad)` | yes (duplicate indices along `dim` read the same cell repeatedly) |

![Basic slicing zero-pads upstream gradients into distinct rows, whereas repeated integer indices accumulate every contribution into the target row.](assets/indexing-scatter-add.svg)

If an embedding table `E` is indexed by token ids `[0, 2, 0]`, row `0` appears in output positions `0` and `2`. A plain non-accumulating write (`index_put_(..., accumulate=False)` or `scatter_`) overwrites row `0`'s gradient with only one of the two contributions and drops the other. Accumulating writes (`_scatter_index_add_dd` / `index_put_(..., accumulate=True)` and `scatter_add_`) sum every contribution landing on the same source cell.

Because `dd.zeros`, `index_put_`, and `scatter_add_` operate on raw `dyad` tensors, backward differentiability under `_grad_enabled = True` is preserved explicitly: attach `_IndexScatterBackward(grad, self.raw_index)` in `SliceBackward` and `IndexBackward`, and attach `_ScatterAddBackward(grad, self.dim, self.index_data)` in `GatherBackward`, **only** when both `_grad_enabled` and `grad.requires_grad` are true. Otherwise return a `Tensor` with `requires_grad=False` and `grad_fn=None`.

> [!CHECK Suppose an embedding table `E` of shape `(4, 3)` is indexed with `idx = [0, 2, 0]` and the upstream gradient is `g = [[1, 2, 3], [10, 20, 30], [4, 5, 6]]`. What is row `0` of `E.grad`, and what would a non-accumulating write produce instead?]
> Row `0` appears at output positions `0` and `2`, so accumulating scatter sums both rows: `[1, 2, 3] + [4, 5, 6] = [5, 7, 9]`. A non-accumulating write drops one contribution (leaving only `[4, 5, 6]` or `[1, 2, 3]`), breaking embedding training whenever two tokens in a batch share an id.

## Specification

Write `SliceBackward`, `IndexBackward`, `GatherBackward`, `Tensor.__getitem__`, and `Tensor.gather`.

```python
class Tensor:
    def __getitem__(self, index): ...
    def gather(self, dim, index): ...

class SliceBackward(Node):
    def __init__(self, x, raw_index): ...
    def apply(self, grad): ...

class IndexBackward(Node):
    def __init__(self, x, raw_index): ...
    def apply(self, grad): ...

class GatherBackward(Node):
    def __init__(self, x, dim, index_data): ...
    def apply(self, grad): ...
```

### Forward methods on `Tensor`

Both methods attach a backward node only when `_grad_enabled` and `self.requires_grad` are both true; otherwise they return `Tensor(out_data, requires_grad=False)`. Indices are never differentiable inputs (no edge is recorded for an index tensor).

- **`Tensor.__getitem__(self, index)`**:
  - Unwraps any `nabla.Tensor` inside `index` with `_unwrap_index(index)` to obtain `raw_index`, and reads `self.data[raw_index]`.
  - When recording gradients, attaches `SliceBackward(self, raw_index)` if `_is_basic_index(raw_index)` is true, and `IndexBackward(self, raw_index)` otherwise.
- **`Tensor.gather(self, dim, index)`**:
  - Accepts either a `nabla.Tensor` or a raw `dd.Tensor` as `index` and computes `self.data.gather(dim, raw_index)`.
  - When recording gradients, normalizes `dim` with `dim % max(self.ndim, 1)` and attaches `GatherBackward(self, norm_dim, raw_index)`.

### Backward nodes

All three nodes record a single input edge `(_make_edge(x),)` and `input_metadata=(InputMetadata(x.shape, x.dtype, x.device),)`, without saving the data tensor `x` itself (storing only `x.shape` and the indexing metadata).

- **`SliceBackward(x, raw_index)`**:
  - `apply(grad)` zero-pads `grad.data` into `x.shape` at `raw_index` (preserving `grad.dtype` and `grad.device`), handling integers, negative indices, stepped slices, `None`, and `...`.
  - Returns a 1-tuple containing a `Tensor` with `requires_grad=True` and `grad_fn=_IndexScatterBackward(grad, self.raw_index)` when `_grad_enabled and grad.requires_grad`, and `requires_grad=False` otherwise.
- **`IndexBackward(x, raw_index)`**:
  - `apply(grad)` scatters `grad.data` into zeros of `x.shape` at `raw_index` with accumulation over repeated indices (supporting integer tensors, lists, boolean masks, multi-tensor broadcast indices, and mixed slice-plus-tensor indices via `_scatter_index_add_dd`).
  - Returns a 1-tuple with `grad_fn=_IndexScatterBackward(grad, self.raw_index)` if and only if `_grad_enabled and grad.requires_grad`, else `requires_grad=False`.
- **`GatherBackward(x, dim, index_data)`**:
  - `apply(grad)` allocates zeros of `x.shape` (with `grad.dtype` and `grad.device`) and accumulates `grad.data` along `self.dim` at `self.index_data` with `scatter_add_`.
  - Returns a 1-tuple with `grad_fn=_ScatterAddBackward(grad, self.dim, self.index_data)` if and only if `_grad_enabled and grad.requires_grad`, else `requires_grad=False`.

## Example (faded)

Let `E` be a float64 tensor of shape `(4, 3)` with `requires_grad=True`:

```python
E = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]
```

1. **Repeated-index lookup (worked).** Indexing `out = E[tensor([0, 2, 0], dtype=dd.int64)]` gives `[[1.0, 2.0, 3.0], [7.0, 8.0, 9.0], [1.0, 2.0, 3.0]]` with `IndexBackward`. Seeding `g = [[1.0, 2.0, 3.0], [10.0, 20.0, 30.0], [4.0, 5.0, 6.0]]` accumulates rows `0` and `2` of `g` into row `0` of `E.grad`, places row `1` of `g` at row `2`, and leaves rows `1` and `3` at zero: `E.grad = [[5.0, 7.0, 9.0], [0.0, 0.0, 0.0], [10.0, 20.0, 30.0], [0.0, 0.0, 0.0]]`.
2. **Stepped basic slice (worked).** `E[1:4:2, 0:2]` selects `[[4.0, 5.0], [10.0, 11.0]]` with `SliceBackward`. Seeding `[[2.0, 4.0], [6.0, 8.0]]` zero-pads into `(4, 3)`: `[[0.0, 0.0, 0.0], [2.0, 4.0, 0.0], [0.0, 0.0, 0.0], [6.0, 8.0, 0.0]]`.
3. **Gather with repeated indices (your turn).** For `E.gather(1, tensor([[0, 0], [2, 1], [1, 1], [0, 2]], dtype=dd.int64))` and upstream gradient `[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]`, scatter-add each row along `dim=1` into zeros of shape `(4, 3)`. Verify row `0` becomes `[3.0, 0.0, 0.0]` and row `2` becomes `[0.0, 11.0, 0.0]`, and confirm with `gradcheck`.

## Constraints

- Forward outputs and gradients are compared against PyTorch 2.15 in float64 (`rtol=1e-9, atol=1e-9`) and float32 (`rtol=1e-5, atol=1e-6`), and verified with `gradcheck` in float64.
- Calling `apply(grad)` on `SliceBackward`, `IndexBackward`, and `GatherBackward` with `_grad_enabled = True` must attach `_IndexScatterBackward` (for slice/index) or `_ScatterAddBackward` (for gather) when `grad.requires_grad` is true, and return `requires_grad=False` and `grad_fn=None` when `grad.requires_grad` is false.
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

Every language model begins with an embedding lookup `E[token_ids]` (advanced indexing with repeated token ids across the batch) and ends with a target log-probability lookup `log_probs.gather(-1, targets)` inside cross-entropy loss. Without accumulating scatter-add in `IndexBackward` and `GatherBackward`, common tokens would silently lose gradient contributions on every training step.
