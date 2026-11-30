After this lesson your library writes through index tensors: `x[index] = value` with tensors, lists, and masks in the index, and `x.index_put_(indices, values, accumulate=False)`. A read with a repeated index returns an element twice. A write with a repeated index sends two values to one cell, and what happens then is the subject of this lesson. It is in the computing group.

## What is already in your file

- `_split_index` and `_index_positions`, which give the cells that `x[index]` reads.
- `__setitem__` from the lesson Writing Through a View, the storage's `_version`, `expand`, `_common_device`, and `dd.tensor(value, dtype=..., device=...)`.
- The docstrings of `put` and `put_add` in `Device`, `strided_positions`, and the given `_wrap_int64`.
- Four given checks. `_check_number(value, dtype, unpack=True)` raises for a value that is not a Python number and for a number that PyTorch refuses to store in the dtype. `_check_tensor(value, name)` and `_check_tensor_list(tensors, name)` raise `TypeError` for an argument that is not a tensor, or not a list or a tuple of tensors. `_check_no_overlap(dst, *inputs)` raises `RuntimeError` when one of `inputs` shares cells with `dst`, by PyTorch's test, which builds on the lesson When Views Overlap.

Search the file for the comment line `# ---- dyad-index-put ----`: the stubs sit under it in three places. One more line is yours: in `__setitem__`, replace `raise NotImplementedError  # dyad-index-put` with `return self._setitem_tensors(index, value)`.

## Mental model

**A write is a read turned around.** `x[index]` computes storage positions and `take` copies those cells out. A write computes the same positions, and the kernel `put(dst_buffer, positions, src)` copies `src[i]` into the cell `positions[i]` of the buffer. The buffer is the storage of `x`, so every view of it sees the write.

**A repeated position.** In `x[dd.tensor([0, 0, 2])] = dd.tensor([1.0, 2.0, 3.0])` the values 1 and 2 both go to cell 0, and one of them stays. Which one is not specified. PyTorch's documentation calls the result undefined, because its kernel may write in parallel. Your device contract says the same: the cell ends up holding one of the values written to it.

**An accumulating write** adds instead. The kernel `put_add` sets `dst_buffer[p]` to `dst_buffer[p] + src[i]`, so every value counts, in whatever order they come. With the same index and values on zeros, cell 0 holds 3.

![Values 1 and 2 are both sent to cell 0. `put` leaves one of them, and `put_add` leaves their sum.](assets/repeated-position.svg)

**One flag chooses.** `index_put_` is the method under both. It computes the positions once and passes them to `put`, or with `accumulate=True` to `put_add`. Nothing else differs between a plain write and an accumulating one.

> [!CHECK `x = dd.zeros(3)` and `i = dd.tensor([0, 0, 2])`. What is `x` after `x[i] += 1`?]
> `[1.0, 0.0, 1.0]`. Python runs `x[i] = x[i] + 1`. `x[i]` is a copy, `[0.0, 0.0, 0.0]`. Adding 1 gives `[1.0, 1.0, 1.0]`, and the plain write stores 1 in cell 0 twice. Counting needs the accumulating write: `x.index_put_((i,), dd.tensor(1.0), accumulate=True)` gives `[2.0, 0.0, 1.0]`.

## Specification

```python
class PythonDevice(Device):
    def put(self, dst_buffer, positions, src): ...
    def put_add(self, dst_buffer, positions, src): ...

def _index_put(t, index, value, kernel): ...

class Tensor:
    def _setitem_tensors(self, index, value): ...
    def index_put_(self, indices, values, accumulate=False): ...
```

**The kernels.** `positions` (int64) and `src` are views of one shape, each walked by its own offset and strides. `dst_buffer` is a whole buffer, and an element of `positions` is a position in it, used as it is. `put` stores `src[i]` there. `put_add` adds `src[i]` to the cell: an int64 sum outside the range of int64 wraps around (`_wrap_int64`), and in a bool buffer the sum is a logical or, which leaves true or false in the cell. No other cell changes, and both return `None`.

**`_index_put(t, index, value, kernel)`** is the write itself. `index` is a tuple that holds an index tensor, a list, or a mask, `value` is a tensor, and `kernel` is `"put"` or `"put_add"`. The positions are `_index_positions` of what `_split_index(t, index)` returns. `value` is expanded to the shape of the positions and written by one call of the named kernel, and the storage's `_version` goes up by 1, also when the index names no cell. A `t` with a stretched axis is written like any other. It returns `None`, and raises

- the errors of the two helpers, as `t[index]` does,
- `RuntimeError` for a `value` of another dtype than `t`, on another device, or of a shape that does not expand to the shape of the positions,
- `RuntimeError` when `_check_no_overlap` refuses `value`, as it was passed, or an int64 tensor of `index`.

Every check comes before the write: a call that raises leaves the storage and `_version` as they were.

**`_setitem_tensors(index, value)`** gets the index as a tuple and returns `None`.

- A `value` that is not a tensor is checked by `_check_number(value, self.dtype, unpack=True)` and becomes a 0-d tensor of the dtype of `self` on its device.
- A tensor `value` loses its leading axes of size 1, all of them. PyTorch's assignment does that, so a value of shape `(1, 1, 3)` can be written to a result of shape `(2, 3)`.

The write is `_index_put(self, index, value, "put")`.

**`index_put_(indices, values, accumulate=False)`** writes the tensor `values` to the cells of `self[tuple(indices)]` and returns `self`. `indices` is a tuple or a list of index tensors, at least one and at most one per axis. With `accumulate=True` the kernel is `"put_add"`, otherwise `"put"`. It raises

- `TypeError` when `indices` is not a tuple or a list of tensors, when `values` is not a tensor, and when `accumulate` is not a bool,
- `RuntimeError` for empty `indices`,
- what `_index_put` raises. The leading axes of size 1 are not dropped here: only assignment does that.

## Example

```python
x = dd.zeros(2, 3)
i = dd.tensor([1, 1, 0])
v = dd.tensor([[10.0, 20.0, 30.0], [1.0, 2.0, 3.0]])
x[:, i] = v
```

The positions of `x[:, i]` are `[[1, 1, 0], [4, 4, 3]]`. `put` pairs them with `v`: cell 1 gets 10 and 20, cell 0 gets 30, cell 4 gets 1 and 2, cell 3 gets 3. A kernel that writes in row-major order leaves `[[30.0, 20.0, 0.0], [3.0, 2.0, 0.0]]`, and `x._version` is 1. Another kernel may leave 10 and 1 where this one has 20 and 2.

`index_put_` takes no slice, so the rows get an index tensor of their own: with `r = dd.tensor([[0], [1]])`, the index `(r, i)` broadcasts to the same positions. `dd.zeros(2, 3).index_put_((r, i), v, accumulate=True)` sends the same values through `put_add`: `[[30.0, 30.0, 0.0], [3.0, 3.0, 0.0]]`, whatever the order.

Each row below starts from a new `x = dd.zeros(2, 3)`:

| statement | `x` afterwards |
|---|---|
| `x.index_put_((dd.tensor([1, 1]),), v, accumulate=True)` | both rows of `v` are added to row 1: `[[0.0, 0.0, 0.0], [11.0, 22.0, 33.0]]` |
| `x[1, [0, 2]] = 4` | `[[0.0, 0.0, 0.0], [4.0, 0.0, 4.0]]` |
| `x.index_put_([dd.tensor([0, 1]), dd.tensor([2, 2])], dd.tensor(5.0))` | `[[0.0, 0.0, 5.0], [0.0, 0.0, 5.0]]` |
| `x[dd.tensor([1, 0])] = dd.tensor([[[7.0, 8.0, 9.0]]])` | `[[7.0, 8.0, 9.0], [7.0, 8.0, 9.0]]` |
| `x.index_put_((dd.tensor([1, 0]),), dd.tensor([[[7.0, 8.0, 9.0]]]))` | ? |
| `x[dd.tensor([True, False])] = v[1]` | ? |
| `x.index_put_((dd.tensor([1, 1]),), v)` | ? |
| `x[dd.tensor([0, 0])] = dd.tensor([1, 2, 3])` | ? |

## Constraints

- After each write the storage of `x` is compared with what PyTorch 2.15 defines, exactly. For a plain write, a cell that the index names several times must hold one of the values sent to it. The same holds when `put` is called directly on raw buffers.
- Accumulating writes are tested on all four dtypes, with float sums that are exact in any order.
- An index tensor on another device than `x` raises `RuntimeError`, as it does in `x[index]`.
- The tests pass no 0-d mask among the `indices` of `index_put_`, and no one-element view of `x` as the value of a write through a mask.
- On a device that counts calls, each write is one `put` or one `put_add` call, with no single-element write and, without a mask, no download. The tests also run on a device with opaque buffers.
- No NumPy and no PyTorch in your file.

## Why this matters

`y = x[index]` copies element `p` of `x` into every place of `y` whose position is `p`. When a loss changes by `g[i]` per unit of `y[i]`, it changes by the sum of those `g[i]` per unit of `x[p]`. So the gradient for `x` is zeros that take `g` through the same index with `accumulate=True`, and PyTorch computes it with exactly that call. A plain `gx[index] = g` would keep one contribution per cell and drop the rest without an error. The autodiff module of this course builds the backward pass of indexing on the `index_put_` you write here.
