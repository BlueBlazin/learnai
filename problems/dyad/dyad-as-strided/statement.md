After this lesson your library can make any view directly: `as_strided(size, stride, storage_offset)` takes the record itself. Two views that no earlier operation can express are then a few lines each, `diagonal` and `unfold`. This is lesson 5 of 16 and the milestone of the memory group: when it is accepted, every view operation you have written has matched PyTorch on hundreds of random chains, record for record.

## What is already in your file

The three stubs are at the end of your `Tensor` class, under the comment line `# ---- dyad-as-strided ----`. They use:

- `Tensor._make_view(shape, strides, offset)` from lesson 2, which returns a new tensor over the same storage with `_base` set to the root.
- The record of a tensor, `shape`, `_strides`, and `_offset`, and the field `size` of its `_storage`: the number of cells in the storage.
- `_normalize_dim(dim, ndim)` (given), which wraps a negative axis number and raises `IndexError` when it is out of range. For `ndim = 0` it accepts 0 and -1.

## Mental model

Every view of the last three lessons computed a new offset, shape, and strides from an old record and handed them to `_make_view`. `as_strided` skips the computation: the caller writes the record. One condition makes a record valid, and it is about the storage, not about the tensor the view is made from: **every cell the record can reach must exist**.

No stride is negative in PyTorch or in `dyad`, so the element with the largest position is the last one, where every index is `size - 1`:

$$
\text{last} = \text{offset} + \sum_d (\text{size}_d - 1) \cdot \text{stride}_d .
$$

The record is valid when `last` is below the number of cells in the storage. A record with no elements reaches no cell, so its reach is not checked.

Nothing else is required of a record whose sizes, strides, and offset are all 0 or more. Two elements may be the same cell, and the cells need not lie inside the tensor that `as_strided` was called on. That freedom is what the next two views use.

**A diagonal.** In a tensor with two axes, the element `(k, k)` is at `offset + k * strides[0] + k * strides[1]`, which is `offset + k * (strides[0] + strides[1])`. The diagonal is therefore a view with one axis whose stride is the sum of two strides: one step along it is one step along each axis at once.

![The diagonal of a 3 by 4 tensor: each step moves 4 cells for the row and 1 cell for the column.](assets/diagonal-stride.svg)

**Sliding windows.** `unfold(dim, size, step)` cuts an axis into windows of `size` consecutive elements whose starts are `step` apart. When `step` is smaller than `size` the windows overlap, and the view then has more elements than it has cells: an element that lies in two windows is one cell with two indices.

![The three windows of `dd.arange(7).unfold(0, 3, 2)`: cells 2 and 4 each lie in two windows.](assets/unfold-windows.svg)

> [!CHECK `x = dd.arange(7)` and `w = x.unfold(0, 3, 2)`, the three windows of Figure 2. After `w[1, 0] = 99`, which elements of `w` are 99?]
> Two of them, `w[1, 0]` and `w[0, 2]`. Window 1 starts at element $1 \cdot 2 = 2$ of `x`, and window 0 covers elements 0, 1, and 2, so both indices name cell 2. `w` has 9 elements over 7 cells. An answer of one element assumes that window 1 starts where window 0 ends, at element 3. That is the layout for `step = size`, and a view with that layout reads `[3, 4, 5]` as its second window where `[2, 3, 4]` is right.

## Specification

```python
class Tensor:
    def as_strided(self, size, stride, storage_offset=None): ...
    def diagonal(self, offset=0, dim1=0, dim2=1): ...
    def unfold(self, dim, size, step): ...
```

Each returns a view made with `_make_view`: a new tensor object over the storage of `self` whose `_base` is the root. That holds also when the record equals the record of `self`.

### `as_strided(size, stride, storage_offset=None)`

Returns the view with shape `size`, strides `stride`, and offset `storage_offset`.

- `size` and `stride` are tuples or lists of integers.
- `storage_offset` is a position in the storage. It is not relative to `self`. When it is `None`, the offset of `self` is used.
- The shape and strides of `self` are not used at all.

It raises `RuntimeError` in four cases:

- `size` and `stride` differ in length.
- A stride is negative. PyTorch's message is `as_strided: Negative strides are not supported at the moment, got strides: [-1, 1]`.
- A size is negative, or the offset is negative: `x.as_strided((2,), (1,), -1)`. This holds also for a view with no elements.
- The view has one element or more and `last`, as defined above, is not below `self._storage.size`. A 0-d view has one element, at the offset. A view in which some size is 0 is never refused for its reach, whatever its strides and however large its offset.

### `diagonal(offset=0, dim1=0, dim2=1)`

Returns the diagonal of the two axes `dim1` and `dim2` as a view. Call their sizes `n1` and `n2` and their strides `s1` and `s2`.

- Element `k` of the diagonal has index `k` on `dim1` and `k + offset` on `dim2` when `offset >= 0`. When `offset < 0` it has index `k - offset` on `dim1` and `k` on `dim2`. For a matrix, a positive `offset` selects a diagonal above the main one and a negative `offset` one below it.
- The **length** is the number of `k` for which both indices exist: `min(n1, n2 - offset)` for `offset >= 0` and `min(n1 + offset, n2)` for `offset < 0`, and 0 when that is negative.
- The **shape** of the result is the shape of `self` without the axes `dim1` and `dim2`, followed by the length. The diagonal is always the last axis.
- The **strides** are those of the remaining axes, followed by `s1 + s2`.
- The **offset** is the position of element 0 of the diagonal: the offset of `self` plus `offset * s2` for `offset >= 0`, or minus `offset * s1` for `offset < 0`. When the length is 0, the offset of `self` is kept unchanged, as in PyTorch.

`dim1` and `dim2` go through `_normalize_dim`, so an axis out of range raises `IndexError`, and that includes the default `dim2 = 1` on a tensor with one axis. Two equal axes raise `RuntimeError`, also when written as `1` and `-1` of a matrix. A 0-d tensor accepts only 0 and -1 as an axis, which are then the same axis, so `diagonal(0, 0, -1)` on it raises `RuntimeError`.

### `unfold(dim, size, step)`

Returns the sliding windows of axis `dim` as a view. Let `n` be the size of that axis.

- Axis `dim` of the result counts the windows. There are `(n - size) // step + 1` of them: a window that would run past the end of the axis is left out.
- A new last axis of size `size` runs inside a window.
- Element `[..., w, ..., j]` of the result, with `w` on axis `dim` and `j` on the last axis, is the element of `self` with index `w * step + j` on axis `dim` and the same index everywhere else.
- `size` is from 0 to `n`. A `size` above `n` raises `RuntimeError`, as do a negative `size` and a `step` below 1. `dim` goes through `_normalize_dim`.
- A 0-d tensor counts as one axis of size 1: `dim` is 0 or -1, `size` is 0 or 1, and the result has shape `(size,)` and strides `(1,)` at the offset of `self`.

The strides of the result are yours to derive from the third point, the way the diagonal's stride was derived above. The offset does not change.

Build `diagonal` and `unfold` on `as_strided`. Neither reads an element.

## Example

`x` is the int64 tensor of shape `(3, 4)` whose elements are `0` to `11` in row-major order: offset 0, strides `(4, 1)`, and each element equals its storage position.

**`as_strided`.**

| expression | result | why |
|---|---|---|
| `x.as_strided((2, 2), (4, 1), 1)` | `[[1, 2], [5, 6]]` | the record, read by the address formula |
| `x.as_strided((2, 3), (0, 1), 4)` | `[[4, 5, 6], [4, 5, 6]]` | stride 0 repeats a row |
| `x[1:].as_strided((2,), (1,))` | `[4, 5]` | no offset given: that of `x[1:]`, which is 4 |
| `x[1:].as_strided((2,), (1,), 1)` | `[1, 2]` | position 1 of the storage, outside `x[1:]` |
| `x.as_strided((2, 3), (4, 2), 3)` | `[[3, 5, 7], [7, 9, 11]]` | `last` is $3 + 1 \cdot 4 + 2 \cdot 2 = 11$ |
| `x.as_strided((2, 3), (4, 2), 4)` | `RuntimeError` | `last` is 12, and the storage has cells 0 to 11 |

**`diagonal`, in full.** Take `x.diagonal(-1)`. The axes are `dim1 = 0` with `n1 = 3`, `s1 = 4` and `dim2 = 1` with `n2 = 4`, `s2 = 1`.

1. **Indices.** `offset < 0`, so element `k` is `x[k + 1, k]`: the elements `x[1, 0]` and `x[2, 1]`.
2. **Length.** `min(n1 + offset, n2) = min(2, 4) = 2`.
3. **Offset.** Element 0 is `x[1, 0]`, at $0 - (-1) \cdot 4 = 4$.
4. **Stride.** $s_1 + s_2 = 5$.

The view is `as_strided((2,), (5,), 4)`, which reads `[4, 9]`.

| expression | offset | shape | strides | elements |
|---|---|---|---|---|
| `x.diagonal()` | 0 | `(3,)` | `(5,)` | `[0, 5, 10]` |
| `x.diagonal(1)` | 1 | `(3,)` | `(5,)` | `[1, 6, 11]` |
| `x.diagonal(3)` | 3 | `(1,)` | `(5,)` | `[3]` |
| `x.diagonal(4)` | 0 | `(0,)` | `(5,)` | `[]` |
| `x.diagonal(1, 1, 0)` | 4 | `(2,)` | `(5,)` | `[4, 9]` |

With more axes, the others stay in front. For `z = dd.arange(24)` viewed as shape `(2, 3, 4)` with strides `(12, 4, 1)`, `z.diagonal(1, 1, 2)` has offset 1, shape `(2, 3)`, and strides `(12, 5)`: `[[1, 6, 11], [13, 18, 23]]`.

**`unfold`, with the strides left to you.**

| expression | shape | elements |
|---|---|---|
| `dd.arange(7).unfold(0, 3, 2)` | `(3, 3)` | `[[0, 1, 2], [2, 3, 4], [4, 5, 6]]` |
| `dd.arange(7).unfold(0, 3, 1)` | `(5, 3)` | `[[0, 1, 2], [1, 2, 3], ..., [4, 5, 6]]` |
| `dd.arange(7).unfold(0, 2, 3)` | `(2, 2)` | `[[0, 1], [3, 4]]` |
| `x.unfold(1, 2, 2)` | `(3, 2, 2)` | `[[[0, 1], [2, 3]], [[4, 5], [6, 7]], [[8, 9], [10, 11]]]` |
| `x.unfold(0, 2, 1)` | `(2, 4, 2)` | `[[[0, 4], [1, 5], [2, 6], [3, 7]], [[4, 8], [5, 9], [6, 10], [7, 11]]]` |

In the third row a step larger than the size skips element 2, and the window that would start at element 6 does not fit. In the last row the windows run down the columns: `x.unfold(0, 2, 1)[0, 1]` is `[1, 5]`, elements `x[0, 1]` and `x[1, 1]`. Work out the offset and strides of all five before you run them. The first public case compares them with PyTorch's.

Writes go through, as with every view:

```python
d = x.diagonal()
d[1] = -5
x[1, 1].item()        # -5

w = dd.arange(7).unfold(0, 3, 2)
w[1, 0] = 99
w[0, 2].item()        # 99: the same cell
```

A view whose elements share cells is safe to read and to write one element at a time. Lesson 10 adds in-place operations on whole tensors and comes back to what a tensor that overlaps itself means for them.

## Constraints

- Views are compared with PyTorch 2.15 exactly: shape, strides, offset, contiguity, values, shared storage, and `_base`.
- The hidden cases are the gauntlet of this group. They apply seeded random chains of every view operation of lessons 2 to 5 (indexing, `permute`, `transpose`, `mT`, `squeeze`, `unsqueeze`, `contiguous`, `as_strided`, `diagonal`, `unfold`) to your tensors and to PyTorch's and compare after every step. An operation that PyTorch refuses must be refused with the same kind of error.
- No test passes a negative size together with a size of 0 to `as_strided`: PyTorch 2.15 fails on that input with an internal `SystemError`.
- Tensors have at most 6 axes and a few hundred elements.
- No NumPy and no PyTorch in your file.

## Why this matters

`as_strided` is the general view constructor of PyTorch. Its `permute`, `transpose`, `diagonal`, and `unfold` each compute sizes and strides and end in a call of `as_strided`, as yours end in `_make_view`. Once a library has the record and the bounds check, a new kind of view costs a few lines of arithmetic and no new machinery.

`unfold` is the sliding window: the frames of an audio signal, the patches of an image, the n-grams of a token sequence. It makes all of them without copying an element. The other side of that is in PyTorch's documentation of `as_strided`, which warns that the behavior of in-place operations on a view with overlapping elements is undefined. Such a view reads like any tensor, and an in-place operation on it writes some cells more than once.

With this lesson the memory group is complete. A tensor is an offset, a shape, and strides over a storage, and every view is another such record.
