After this lesson your library indexes along one axis. `x.gather(dim, index)` reads one element of `x` for each element of `index`, and `x.index_select(dim, index)` picks whole slices. Both run the `take` kernel from Indexing with Tensors, on positions that take less work to compute. This lesson is in the computing group.

## What is already in your file

- `_checked_index(index, size, dim, error, wrap=False)` and `_axis_positions(size, stride, axis, ndim, device)`, which you wrote for indexing with tensors.
- `x[index]` with an index tensor, the kernel `take(dst, src_buffer, positions)`, and `_operand()`.
- `*` and `+` on int64 tensors, `zeros`, and `reshape`.
- The given `_normalize_dim(dim, ndim)`, which wraps a negative `dim` and raises `IndexError` for one out of range, the given `_check_tensor(value, name)`, which raises `TypeError` for an argument that is not a tensor, and `_common_device`.

Search the file for the comment line `# ---- dyad-gather ----`: the stubs sit under it in two places.

## Mental model

**`gather` reads one element per element of the index.** The result has the shape of `index`. Its element at some coordinates is the element of `x` at the same coordinates, except on axis `dim`, where the coordinate is the number that `index` holds there. For two axes:

```
dim = 0:   out[i][j] = x[index[i][j]][j]
dim = 1:   out[i][j] = x[i][index[i][j]]
```

With `dim = 1` every result element stays in its own row, and `index` names the column to read in that row.

**The position is the address formula with one coordinate swapped.** For the result element at $(i_0, \dots, i_k)$:

$$p = \text{offset} + \text{index}[i_0, \dots, i_k] \cdot \text{strides}[dim] + \sum_{d \ne dim} i_d \cdot \text{strides}[d]$$

As tensors, that is `index * strides[dim]` plus one `_axis_positions` term for every other axis. The coordinate $i_d$ runs over axis $d$ of `index`, so the term has the size of `index` there, not the size of `x`. `index` may be smaller than `x` on those axes, and then only the leading rows or columns are read. On axis `dim` it may have any size.

**`index_select` picks whole slices.** With a 1-D `i`, `x.index_select(1, i)` holds the elements of `x[:, i]`. One list of numbers serves every row, where `gather` has a number for each element.

![With the numbers 2, 0, 3 as a column, `gather` reads one cell in each row. `index_select` with the same three numbers reads three whole columns.](assets/gather-and-select.svg)

**Neither wraps a negative index.** `x[i]` reads $-1$ as the last element. Here every element of `index` must lie in `[0, size)`.

> [!CHECK `x` has shape `(3, 4)` and `index = dd.tensor([[2], [0], [3]])`. What are the shapes of `x.gather(1, index)` and of `x.index_select(1, index.view(3))`?]
> `(3, 1)` and `(3, 3)`. `gather` returns one element per element of `index`: column 2 of row 0, column 0 of row 1, column 3 of row 2. `index_select` returns columns 2, 0, and 3 of every row. Reading `gather` as "take these columns" gives `(3, 3)` for both.

## Specification

```python
def _positions_along(t, dim, index, name, error=RuntimeError): ...

class Tensor:
    def gather(self, dim, index): ...
    def index_select(self, dim, index): ...
```

**`_positions_along(t, dim, index, name, error=RuntimeError)`** returns the positions $p$ above as an int64 tensor with the shape of `index`, on the device of `t`, computed from the offset and strides of `t`. `dim` is already in range. A 0-d `t` and a 0-d `index` each count as one axis of one element, as in PyTorch, and the result still has the shape of `index`. The lesson on `scatter_` calls this function for its writes: keep its name, arguments, and result. It raises

- `RuntimeError` when `index` and `t` differ in the number of axes, or `index` is larger than `t` on an axis other than `dim`,
- `error` when the dtype of `index` is not int64 or an element is outside `[0, t.shape[dim])`: the errors of `_checked_index` with that class and without `wrap`.

`name` is what the message of the size error calls `index` (`"index"` in this lesson). The tests do not read messages.

**`gather(dim, index)`** returns a new contiguous tensor that owns its storage, with the shape of `index` and the dtype and device of `self`. One `take` call fills it from the positions `_positions_along(self, dim, index, "index")`. `dim` may be negative. It raises `TypeError` for an `index` that is not a tensor, `IndexError` for a `dim` out of range, and `RuntimeError` where `_positions_along` does and for an `index` on another device.

An `index` with no elements is PyTorch's exception: the result is an empty tensor of the shape of `index`, and neither its dtype nor its shape is checked. `dim` and the device still are.

**`index_select(dim, index)`** returns `self` with `len(index)` slices on axis `dim`, where slice `i` is slice `index[i]` of `self`. The result is a new contiguous tensor that owns its storage, with the dtype and device of `self`. It is never a view, also when `index` names every slice in order. A 0-d `index` is read as one element. `dim` may be negative. A 0-d `self` counts as one element: `index` must hold exactly one 0, and the result is 0-d. It raises

- `TypeError` for an `index` that is not a tensor,
- `IndexError` for a `dim` out of range and for an `index` with two or more axes,
- `RuntimeError` when the dtype of `index` is not int64, for an `index` on another device, and for a 0-d `self` with an `index` of another length than 1,
- `IndexError` for an element outside `[0, self.shape[dim])`. PyTorch has one exception, which the tests follow: `RuntimeError` when `self` has two or more axes and either `dim` is axis 1 or `self` has no elements. It runs those cases through other kernels.

## Example

```python
x = dd.arange(12).view(3, 4)       # the element at (r, c) is 4 * r + c; strides (4, 1)
index = dd.tensor([[2], [0], [3]])
x.gather(1, index)                 # [[2], [4], [11]]
```

The index term is `index * 1`, which is `[[2], [0], [3]]`. Axis 0 is the other axis. `index` has size 3 on it, so its term is `arange(3) * 4` with shape `(3, 1)`: `[[0], [4], [8]]`. With offset 0 the sum is `[[2], [4], [11]]`, and `take` reads those three cells.

```python
x.gather(0, dd.tensor([[2, 0, 0, 1]]))    # [[8, 1, 2, 7]]
```

Now the index term is `[[2, 0, 0, 1]] * 4`, and axis 1 adds `arange(4) * 1` with shape `(1, 4)`. The index has one row where `x` has three.

| expression | result |
|---|---|
| `x.gather(1, dd.tensor([[3, 3], [0, 1]]))` | positions `[[3, 3], [4, 5]]`, and here the values are the positions |
| `x.mT.gather(1, dd.tensor([[2], [0]]))` | strides `(1, 4)`: positions `[[8], [1]]` |
| `x.index_select(1, dd.tensor([2, 0, 3]))` | `[[2, 0, 3], [6, 4, 7], [10, 8, 11]]` |
| `x.index_select(0, dd.tensor(1))` | `[[4, 5, 6, 7]]`, shape `(1, 4)` |
| `x[0].gather(0, dd.tensor(3))` | a 0-d tensor that holds 3 |
| `x[1:, ::2].gather(0, dd.tensor([[1, 0]]))` | ? |
| `x.index_select(0, dd.tensor([2, 2]))` | ? |
| `x.gather(1, dd.tensor([[-1]]))` | ? |

## Constraints

- Results are compared with PyTorch 2.15 exactly, on shape, dtype, and values, for tensors of every dtype that are strided, expanded, and offset, and for index tensors that are views. `_positions_along` is also called directly.
- The tests include 0-d tensors, tensors and index tensors with no elements, and an `index` on another device for a `self` with one axis and with two.
- On a device that counts calls, each method makes one `take` call, with no download and no single-element write. The host reads at most two single elements in `gather`, for the bounds of `index`, and at most four in `index_select`. The tests also run on a device with opaque buffers.
- No NumPy and no PyTorch in your file.

## Why this matters

The loss of a language model is a `gather`. With log-probabilities `logp` of shape `(N, V)` and target tokens `y` of shape `(N,)`, `logp.gather(1, y.view(N, 1))` is the log-probability each row gives its target, and the loss is minus the mean. The last lesson of this module computes it that way.

`index_select` on axis 0 of an embedding table is the lookup of one row per token. PyTorch's embedding layer is that call.
