After this lesson your library writes along one axis in place. `x.scatter_(dim, index, src)` and `x.scatter_add_(dim, index, src)` are the write halves of `gather`, and `x.index_add_(dim, index, source)` is the accumulating write half of `index_select`. You add no kernel and no new position formula: every method reuses `_positions_along` and the `put` and `put_add` kernels you already built. This lesson is in the computing group.

## What is already in your file

- `_positions_along(t, dim, index, name, error=RuntimeError)` from `gather` and `index_select`.
- The device kernels `put(dst_buffer, positions, src)` and `put_add(dst_buffer, positions, src)` from Writing with Index Tensors.
- `_check_no_internal_overlap(t)` from When Views Overlap and the given `_check_no_overlap(dst, *inputs)` from Writing with Index Tensors.
- The given `_check_tensor`, `_check_number(value, dtype)`, `_normalize_dim`, `_common_device`, `reshape`, `expand`, `dd.tensor`, and `_operand()`.
- Two given shape validators for this lesson: `_check_scatter_shapes(t, dim, index, src)` and `_check_index_add(t, dim, index, source)`. Their docstrings state the exact PyTorch errors they raise.

Search the file for the comment line `# ---- dyad-scatter ----`: the stubs sit under it in two places.

## Mental model

**`scatter_` is `gather` run backward.** In `gather`, element `(i, j, k)` reads from `x[i][index[i][j][k]][k]` (for `dim = 1`). In `scatter_`, element `(i, j, k)` writes `src[i][j][k]` into that same cell:

```
dim = 0:   self[index[i][j]][j] = src[i][j]
dim = 1:   self[i][index[i][j]] = src[i][j]
```

Those destination cells are exactly `_positions_along(self, dim, index, "index")`. Once `src` is sliced to the corner of `index`'s shape (`src[:n0, :n1, ...]`), `positions` and `src` have one shape and `put` (or `put_add` for `scatter_add_`) does the write in one kernel call.

**Repeated indices follow the same rule as `index_put_`.** In `scatter_`, if two elements of `index` name the same cell of `self`, the cell ends up holding one of the values sent to it, and which one is unspecified. In `scatter_add_` and `index_add_`, every value is added to the cell, so all contributions count regardless of order.

**`index_add_` expands its 1-D index to reuse `_positions_along`.** For `dim = 0`, `self[index[i]] += source[i]` adds whole slices along `dim`. Reshaping `index` to size `len(index)` on axis `dim` and `1` on every other axis, then calling `expand(source.shape)`, turns that 1-D vector into an index tensor of `source`'s shape. Passing it to `_positions_along` produces the exact storage position for every element of `source`, and `put_add` adds them all in one call.

![`scatter_add_` accumulates single elements along axis 1; `index_add_` accumulates whole rows along axis 0.](assets/scatter-and-index-add.svg)

> [!CHECK `x` has shape `(2, 4)`, `index = dd.tensor([[2, 0], [3, 1]])`, and `src` has shape `(2, 3)`. Which elements of `src` does `x.scatter_(1, index, src)` write?]
> Only the `(2, 2)` corner `src[:2, :2]`. `src` may be larger than `index` on any axis, and the extra elements are ignored. Passing all of `src` to `put` without slicing fails because `positions` and `src` would not have the same shape.

## Specification

```python
def _scatter(kernel, t, dim, index, src): ...

class Tensor:
    def scatter_(self, dim, index, src): ...
    def scatter_add_(self, dim, index, src): ...
    def index_add_(self, dim, index, source): ...
```

**`_scatter(kernel, t, dim, index, src)`** is the shared front end of `scatter_` and `scatter_add_`. `kernel` is `"put"` or `"put_add"`.

- `index` is an int64 tensor with as many axes as `t`. `src` is a tensor of `t.dtype` with as many axes as `index` and at least its size on every axis; only the corner `src[:n0, ..., :nk]` matching `index.shape` is written. With `"put"`, `src` may also be a Python number, which acts as a tensor of `index.shape` filled with that number (expanded as a view, not copied).
- A 0-d tensor counts as one axis of one element for `t`, `index`, and `src` alike.
- `dim` may be negative. Positions come from `_positions_along(t, dim, index, "index")`, and one call to `kernel` writes them into `t._storage.buffer`. `t._storage._version` increases by 1 and `t` is returned.
- An `index` with no elements writes nothing and skips `_check_scatter_shapes`, `_positions_along`, and the kernel call (its dtype, rank, and sizes are not checked). Everything else still runs: `index` is a tensor, `src` is valid and matches `t.dtype`, devices match, `dim` is in range, both overlap checks pass, and `_version` increases by 1.
- Every check runs before any cell or `_version` changes. Raises:
  - `TypeError` for a non-tensor `index`, a non-tensor `src` with `"put_add"`, or a number refused by `_check_number(src, t.dtype)` with `TypeError`,
  - `IndexError` for `dim` out of range, or when `_check_scatter_shapes` raises `IndexError`,
  - `RuntimeError` for tensors on different devices, a tensor `src` of another dtype, a refusal from `_check_no_internal_overlap(t)` or `_check_no_overlap(t, *inputs)`, or errors from `_check_number`, `_check_scatter_shapes`, and `_positions_along`.

**`scatter_(dim, index, src)`** calls `_scatter("put", self, dim, index, src)`. Where two elements of `index` name the same cell of `self`, one of their values stays.

**`scatter_add_(dim, index, src)`** calls `_scatter("put_add", self, dim, index, src)`. Every value for a repeated cell is added to it. A non-tensor `src` raises `TypeError`.

**`index_add_(dim, index, source)`** adds slices of `source` into slices of `self` along `dim` in place, increments `_version` by 1, and returns `self`.

- `_check_index_add(self, dim, index, source)` validates the argument types, `dim`, `index` rank and dtype, `source` dtype, and exact shape agreement (`source` has `len(index)` along `dim` and matches `self` on every other axis, with no broadcasting) and returns normalized `dim`.
- Also checks `_common_device(self, index, source)`, `_check_no_internal_overlap(self)`, and `_check_no_overlap(self, index, source)` before writing.
- A 0-d `self` with a 0-d `source` counts as one axis of one element. A 0-d `index` counts as one element.
- Shapes `index` along `dim`, expands it to `source.shape`, calls `_positions_along`, and writes with one `put_add` call. Unlike `scatter_`, an empty `index` still runs every check and bumps `_version`.
- For an element of `index` outside `[0, self.shape[dim])`, negative indices do not wrap. Following PyTorch's kernels, out-of-range raises `RuntimeError` when `self` has two or more axes and `dim` is either the first (`0`) or the last (`self.ndim - 1`), and `IndexError` otherwise. Nothing is written when any check raises.
- On empty edge cases where PyTorch skips validation (`scatter_(0, empty, 1e40)` and `zeros(0, 4).index_add_(0, [99], zeros(1, 4))`), `dyad` still checks scalar range and index bounds and raises `RuntimeError`.

## Example

```python
x = dd.zeros(2, 4)
idx = dd.tensor([[2, 0], [3, 1]])
src = dd.tensor([[10.0, 20.0, 99.0], [30.0, 40.0, 99.0]])
x.scatter_(1, idx, src)
# [[20.0, 0.0, 10.0, 0.0], [0.0, 40.0, 0.0, 30.0]]
```

Only the `(2, 2)` corner of `src` is read, so the `99.0` column is ignored. For `x` with strides `(4, 1)`, `_positions_along(x, 1, idx, "index")` gives `[[2, 0], [7, 5]]`, and `put` writes `10, 20, 30, 40` into cells `2, 0, 7, 5`.

Each row below starts from fresh zeros of the shown shape:

| call | result |
|---|---|
| `dd.zeros(2, 4).scatter_add_(1, dd.tensor([[1, 1, 3], [0, 2, 0]]), dd.tensor([[1.0, 2.0, 4.0], [8.0, 16.0, 32.0]]))` | `[[0.0, 3.0, 0.0, 4.0], [40.0, 0.0, 16.0, 0.0]]` |
| `dd.zeros(3, 4).scatter_(1, dd.tensor([[2], [0], [3]]), 1.0)` | one-hot rows: `[[0,0,1,0], [1,0,0,0], [0,0,0,1]]` |
| `dd.zeros(3, 4).index_add_(0, dd.tensor([2, 0, 2]), dd.tensor([[1.,2.,3.,4.], [10.,20.,30.,40.], [100.,200.,300.,400.]]))` | `[[10.,20.,30.,40.], [0.,0.,0.,0.], [101.,202.,303.,404.]]` |
| `dd.zeros(2, 4).index_add_(1, dd.tensor([3, 1, 3]), dd.tensor([[1.,2.,4.], [10.,20.,40.]]))` | ? |
| `dd.zeros(3, 4).index_add_(0, dd.tensor([1]), dd.tensor([[1.0]]))` | ? |

## Constraints

- After each write, `self` and its whole storage are compared against PyTorch 2.15 exactly (using float values whose sums are exact in any order). For plain `scatter_` with repeated indices, a cell named several times must hold one of the values sent to it; no order is required.
- All four dtypes are tested, including int64 wraparound and bool logical-or accumulation in `scatter_add_` and `index_add_`.
- Tensors on different devices raise `RuntimeError`, including when `index` is empty.
- On a device that counts calls, each non-empty write makes one `put` or `put_add` call, no single-element write, no download, and at most 2 single-element reads for `scatter_`/`scatter_add_` (at most 4 for `index_add_`). The tests also run on a device with opaque buffers.
- No NumPy and no PyTorch in your file.

## Why this matters

`scatter_add_` is the backward pass of `gather`: when a cross-entropy loss reads one logit per row via `logp.gather(1, targets.view(N, 1))`, its gradient scatters the upstream gradient back into a zero tensor of shape `(N, V)`. `index_add_` is the backward pass of `index_select` and embedding lookups, accumulating gradients for every token occurrence into the matching row of the embedding table.
