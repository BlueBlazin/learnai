After this lesson your library writes through index tensors: `x[index] = value` with tensors, lists, and masks in the index, `scatter_`, `scatter_add_`, and `index_add_`. A read with a repeated index returns an element twice. A write with a repeated index sends two values to one cell, and what happens then is the subject of this lesson. It is in the computing group.

## What is already in your file

- `_split_index` and `_index_positions`, which give the cells that `x[index]` reads, and `_positions_along`, which gives the cells that `gather` reads.
- `__setitem__` from the lesson Writing Through a View, and the storage's `_version`.
- `_check_no_internal_overlap`, `_common_device`, `_normalize_dim`, `expand`, `reshape`, and `dd.tensor(value, dtype=..., device=...)`.
- The docstrings of `put` and `put_add` in `Device`, `strided_positions`, and the given `_wrap_int64`.

Search the file for the comment line `# ---- dyad-index-put ----`: the stubs sit under it in three places. One more line is yours: in `__setitem__`, replace the `raise NotImplementedError` for an index that holds a list or a tensor with `return self._setitem_tensors(index, value)`.

## Mental model

**A write is a read turned around.** `x[index]` computes storage positions and `take` copies those cells out. `x[index] = value` computes the same positions, and the kernel `put(dst_buffer, positions, src)` copies `src[i]` into the cell `positions[i]` of the buffer. The buffer is the storage of `x`, so every view of it sees the write. Each read you have has its write:

| write | cells | kernel |
|---|---|---|
| `x[index] = value` | those `x[index]` reads | `put` |
| `x.scatter_(dim, index, src)` | those `x.gather(dim, index)` reads | `put` |
| `x.scatter_add_(dim, index, src)` | the same | `put_add` |
| `x.index_add_(dim, index, source)` | those `x.index_select(dim, index)` reads | `put_add` |

**A repeated position.** In `x[dd.tensor([0, 0, 2])] = dd.tensor([1.0, 2.0, 3.0])` the values 1 and 2 both go to cell 0, and one of them stays. PyTorch does not say which: its documentation calls the result undefined for assignment and says of `scatter_` that one of the values "will be picked arbitrarily". Your `put` walks the index in row-major order, so the last one stays. The tests of the methods accept any of the values sent to a cell.

![Values 1 and 2 are both sent to cell 0. `put` leaves the one written last, and `put_add` leaves their sum.](assets/repeated-position.svg)

**An accumulating write** adds instead: `put_add` sets `dst_buffer[p]` to `dst_buffer[p] + src[i]`. Every value counts, in whatever order they come. `x.index_add_(0, dd.tensor([0, 0, 2]), dd.tensor([1.0, 2.0, 3.0]))` on zeros gives `[3.0, 0.0, 3.0]`.

> [!CHECK `x = dd.zeros(3)` and `i = dd.tensor([0, 0, 2])`. What is `x` after `x[i] += 1`?]
> `[1.0, 0.0, 1.0]`. Python runs `x[i] = x[i] + 1`. `x[i]` is a copy, `[0.0, 0.0, 0.0]`. Adding 1 gives `[1.0, 1.0, 1.0]`, and the plain write stores 1 in cell 0 twice. Counting needs the accumulating write: `x.index_add_(0, i, dd.ones(3))` gives `[2.0, 0.0, 1.0]`.

## Specification

```python
class PythonDevice(Device):
    def put(self, dst_buffer, positions, src): ...
    def put_add(self, dst_buffer, positions, src): ...

def _scatter(kernel, t, dim, index, src): ...

class Tensor:
    def _setitem_tensors(self, index, value): ...
    def scatter_(self, dim, index, src): ...
    def scatter_add_(self, dim, index, src): ...
    def index_add_(self, dim, index, source): ...
```

**The kernels.** `positions` (int64) and `src` are views of one shape, each walked by its own offset and strides. `dst_buffer` is a whole buffer, and an element of `positions` is a position in it, used as it is. `put` stores `src[i]` there, and for a repeated position the value written last stays. `put_add` adds `src[i]` to the cell, and an int64 sum outside the range of int64 wraps around (`_wrap_int64`). No other cell changes, and both return `None`.

**The four writes** check everything before they write. A call that raises leaves the storage and `_version` as they were, and tensors on two devices raise `RuntimeError` in all four. A call that succeeds makes one kernel call and raises the storage's `_version` by 1, also when the index names no cell.

**`_setitem_tensors(index, value)`** gets the index as a tuple. The positions are `_index_positions` of what `_split_index(self, index)` returns. `value` is a Python number, which is cast to the dtype of `self`, or a tensor of that dtype. It is expanded to the shape of the positions and written by `put`. The method returns `None`. It raises the errors of the two helpers, and `RuntimeError` for a tensor `value` of another dtype or of a shape that does not expand to that of the positions.

**`_scatter(kernel, t, dim, index, src)`** writes `src` to the positions `_positions_along(t, dim, index, "index")` with the kernel named by `kernel`, `"put"` or `"put_add"`, and returns `t`. `dim` may be negative. `src` is one of two things:

- a tensor of the dtype of `t`, at least as large as `index` on every axis. Only its corner of the shape of `index` is used: `src[:n0, :n1, ...]`.
- a Python number, which is cast to the dtype of `t` and written to every position.

It raises `IndexError` for a `dim` out of range, and `RuntimeError` where `_positions_along` does, for a tensor `src` of another dtype or smaller than `index` on some axis, and when `_check_no_internal_overlap(t)` refuses `t`.

**`scatter_(dim, index, src)`** returns `_scatter("put", self, dim, index, src)`, and **`scatter_add_(dim, index, src)`** returns `_scatter("put_add", self, dim, index, src)`.

**`index_add_(dim, index, source)`** adds slice `i` of `source` along `dim` to slice `index[i]` of `self`, with one `put_add` call, and returns `self`. `index` is a 1-D int64 tensor. `source` has the dtype of `self` and its shape, except that its size on `dim` is `len(index)`. `dim` may be negative. It raises `IndexError` for a `dim` out of range, and `RuntimeError` when

- `len(index)` is not `source.shape[dim]`, or `source` has another dtype or another size off `dim`,
- the dtype of `index` is not int64, or an element is outside `[0, self.shape[dim])`,
- `_check_no_internal_overlap(self)` refuses `self`.

## Example

```python
x = dd.zeros(2, 3)
i = dd.tensor([1, 1, 0])
v = dd.tensor([[10.0, 20.0, 30.0], [1.0, 2.0, 3.0]])
x[:, i] = v
```

The positions of `x[:, i]` are `[[1, 1, 0], [4, 4, 3]]`. `put` walks them beside `v`: cell 1 gets 10 and then 20, cell 0 gets 30, cell 4 gets 1 and then 2, cell 3 gets 3. Now `x` is `[[30.0, 20.0, 0.0], [3.0, 2.0, 0.0]]` and `x._version` is 1. PyTorch may leave 10 and 1 where you have 20 and 2.

`x.index_add_(1, i, v)` on new zeros sends the same values to the same positions through `put_add`: `[[30.0, 30.0, 0.0], [3.0, 3.0, 0.0]]`.

Each row below starts from a new `x = dd.zeros(2, 3)`:

| statement | `x` afterwards |
|---|---|
| `x.scatter_add_(1, dd.tensor([[1, 1, 0], [2, 0, 2]]), v)` | positions `[[1, 1, 0], [5, 3, 5]]`: `[[30.0, 30.0, 0.0], [2.0, 0.0, 4.0]]` |
| `x.scatter_(1, dd.tensor([[2], [0]]), 7.0)` | `[[0.0, 0.0, 7.0], [7.0, 0.0, 0.0]]` |
| `x.scatter_add_(0, dd.tensor([[1, 0, 1]]), v)` | the index has one row, so row 0 of `v` is used: `[[0.0, 20.0, 0.0], [10.0, 0.0, 30.0]]` |
| `x[1, [0, 2]] = 4` | `[[0.0, 0.0, 0.0], [4.0, 0.0, 4.0]]` |
| `x[dd.tensor([True, False])] = v[1]` | ? |
| `x.index_add_(0, dd.tensor([1, 1]), v)` | ? |
| `x[dd.tensor([0, 0])] = dd.tensor([1, 2, 3])` | ? |

## Constraints

- After each write the storage of `x` is compared with what PyTorch 2.15 defines, exactly. For a plain write, a cell that the index names several times must hold one of the values sent to it. The kernels are also called directly on raw buffers, where `put` must keep the last value.
- `x` has one or more axes. A tensor `value` has no more axes than `x[index]`. A tensor `src` has as many axes as `index`, and `scatter_add_` gets a tensor. No tensor that is written shares its storage with `x`. An index that must be refused has at least one element.
- The accumulating writes are tested on float32, float64, and int64, with sums that are exact in any order.
- On a device that counts calls, each write is one `put` or one `put_add` call, with no single-element write and, without a mask, no download. The tests also run on a device with opaque buffers.
- No NumPy and no PyTorch in your file.

## Why this matters

An embedding lookup `out = weight[tokens]` reads row `r` of the table once for every position that holds token `r`. The gradient of the loss for row `r` is the sum of the gradients of all those outputs, and `zeros.index_add_(0, tokens, grad_out)` is that sum. A plain `g[tokens] = grad_out` would keep one position per token and drop the rest without an error. The autodiff module of this course builds the backward pass of indexing and of `gather` on the accumulating writes you write here.
