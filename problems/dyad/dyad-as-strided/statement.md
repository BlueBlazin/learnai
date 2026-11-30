After this lesson your library can make any view directly: `as_strided(size, stride, storage_offset)` takes the record itself. Two views that no earlier operation can express, `diagonal` and `unfold`, are then a few lines each. This is the milestone of the memory group: when it is accepted, every view operation you have written has matched PyTorch on hundreds of random chains.

## What is already in your file

The three stubs use `Tensor._make_view(shape, strides, offset)`, the record of a tensor (`shape`, `_strides`, `_offset`), the field `size` of its `_storage` (the number of cells), and `_normalize_dim(dim, ndim)`, which for `ndim = 0` accepts 0 and -1.

Search the file for the comment line `# ---- dyad-as-strided ----`: the stubs sit under it in one place.

## Mental model

Every view so far computed a new offset, shape, and strides from an old record and handed them to `_make_view`. `as_strided` skips the computation: the caller writes the record. One condition makes a record valid, and it concerns the storage, not the tensor the view is made from: **every cell the record can reach must exist**.

No stride is negative in PyTorch or in `dyad`, so the element with the largest position is the last one, where every index is `size - 1`:

$$
\text{last} = \text{offset} + \sum_d (\text{size}_d - 1) \cdot \text{stride}_d .
$$

The record is valid when `last` is below the number of cells in the storage. Nothing else is required: two elements may be the same cell, and the cells need not lie inside the tensor that `as_strided` was called on.

**A diagonal.** In a tensor with two axes, the element `(k, k)` is at `offset + k * strides[0] + k * strides[1]`, which is `offset + k * (strides[0] + strides[1])`. The diagonal is a view with one axis whose stride is the sum of two strides.

![The diagonal of a 3 by 4 tensor: each step moves 4 cells for the row and 1 cell for the column.](assets/diagonal-stride.svg)

**Sliding windows.** `unfold(dim, size, step)` cuts an axis into windows of `size` consecutive elements whose starts are `step` apart. When `step` is smaller than `size` the windows overlap, and the view has more elements than it has cells.

![The three windows of `dd.arange(7).unfold(0, 3, 2)`: cells 2 and 4 each lie in two windows.](assets/unfold-windows.svg)

> [!CHECK `x = dd.arange(7)` and `w = x.unfold(0, 3, 2)`, the three windows of Figure 2. After `w[1, 0] = 99`, which elements of `w` are 99?]
> Two of them, `w[1, 0]` and `w[0, 2]`. Window 1 starts at element $1 \cdot 2 = 2$ of `x`, and window 0 covers elements 0, 1, and 2, so both indices name cell 2. An answer of one element assumes that window 1 starts where window 0 ends, which is the layout for `step = size`.

## Specification

```python
class Tensor:
    def as_strided(self, size, stride, storage_offset=None): ...
    def diagonal(self, offset=0, dim1=0, dim2=1): ...
    def unfold(self, dim, size, step): ...
```

Each returns a view made with `_make_view`: a new tensor object over the storage of `self` whose `_base` is the root, also when the record equals the record of `self`. Build `diagonal` and `unfold` on `as_strided`. Neither reads an element.

### `as_strided`

Returns the view with shape `size` and strides `stride`, which are tuples or lists of integers, at offset `storage_offset`: a position in the storage, not relative to `self`. `None` means the offset of `self`. The shape and strides of `self` are not used.

It raises `RuntimeError` when:

- `size` and `stride` differ in length;
- a stride is negative;
- a size or the offset is negative, also for a view with no elements: `x.as_strided((0,), (1,), -1)`;
- the view has one element or more and `last` is not below `self._storage.size`. A 0-d view has one element, at the offset. A view in which some size is 0 reaches no cell and is never refused for its reach.

### `diagonal`

Returns the diagonal of the axes `dim1` and `dim2`, whose sizes are `n1` and `n2` and whose strides are `s1` and `s2`.

- Element `k` has index `k` on `dim1` and `k + offset` on `dim2` when `offset >= 0`, and index `k - offset` on `dim1` and `k` on `dim2` when `offset < 0`.
- The **length** is the number of `k` for which both indices exist: `min(n1, n2 - offset)` for `offset >= 0` and `min(n1 + offset, n2)` for `offset < 0`, and 0 when that is negative.
- The **shape** is the shape of `self` without the axes `dim1` and `dim2`, followed by the length. The **strides** are those of the remaining axes, followed by `s1 + s2`.
- The **offset** is the position of element 0: the offset of `self` plus `offset * s2` for `offset >= 0`, or minus `offset * s1` for `offset < 0`. When the length is 0, the offset of `self` is kept, as in PyTorch.

`dim1` and `dim2` go through `_normalize_dim`, so an axis out of range raises `IndexError`, and that includes the default `dim2 = 1` on a tensor with one axis. Two equal axes raise `RuntimeError`, also when written as `1` and `-1` of a matrix. On a 0-d tensor 0 and -1 are the same axis, so `diagonal(0, 0, -1)` raises `RuntimeError`.

### `unfold`

Returns the sliding windows of axis `dim`, whose size is `n`.

- Axis `dim` of the result counts the windows that fit: `(n - size) // step + 1`.
- A new last axis of size `size` runs inside a window.
- Element `[..., w, ..., j]` of the result, with `w` on axis `dim` and `j` on the last axis, is the element of `self` with index `w * step + j` on axis `dim` and the same index everywhere else.
- `size` is from 0 to `n`. A larger `size`, a negative `size`, and a `step` below 1 raise `RuntimeError`. `dim` goes through `_normalize_dim`.
- A 0-d tensor counts as one axis of size 1: `dim` is 0 or -1, `size` is 0 or 1, and the result has shape `(size,)` and strides `(1,)` at the offset of `self`.

The strides are yours to derive from the third point, the way the diagonal's stride was derived. The offset does not change.

## Example

`x` is the int64 tensor of shape `(3, 4)` whose elements are `0` to `11` in row-major order: offset 0, strides `(4, 1)`.

```python
x[1:].as_strided((2,), (1,))        # [4, 5]: no offset given, so that of x[1:], which is 4
x[1:].as_strided((2,), (1,), 1)     # [1, 2]: position 1 of the storage, outside x[1:]
x.as_strided((2, 3), (4, 2), 3)     # [[3, 5, 7], [7, 9, 11]]: last is 3 + 1 * 4 + 2 * 2 = 11
x.as_strided((2, 3), (4, 2), 4)     # RuntimeError: last is 12, and the storage has cells 0 to 11
```

**`x.diagonal(-1)`.** `offset < 0`, so element `k` is `x[k + 1, k]`. The length is `min(3 - 1, 4) = 2`. Element 0 is `x[1, 0]`, at $0 - (-1) \cdot 4 = 4$, and the stride is $4 + 1 = 5$. The view is `as_strided((2,), (5,), 4)`, which reads `[4, 9]`. `x.diagonal(1, 1, 0)` is the same view, and `x.diagonal(4)` is past the corner: shape `(0,)`, strides `(5,)`, offset 0.

**`unfold`, with the offset and strides left to you.** Work them out before you run these; the first public case compares them with PyTorch's.

```python
dd.arange(7).unfold(0, 3, 2)        # shape (3, 3): [[0, 1, 2], [2, 3, 4], [4, 5, 6]]
dd.arange(7).unfold(0, 2, 3)        # shape (2, 2): [[0, 1], [3, 4]]
```

In the second line a step larger than the size skips element 2, and the window that would start at element 6 does not fit. `x.unfold(0, 2, 1)` has shape `(2, 4, 2)`: its windows run down the columns, and element `[0, 1]` of it is `[1, 5]`.

## Constraints

- Views are compared with PyTorch 2.15 exactly: shape, strides, offset, contiguity, values, shared storage, and `_base`.
- The hidden cases are the gauntlet of this group: seeded random chains of every view operation so far and of `contiguous`, compared with PyTorch after every step. An operation that PyTorch refuses must be refused with the same kind of error.
- No test passes a negative size together with a size of 0 to `as_strided`: PyTorch 2.15 fails on that input with an internal `SystemError`.
- Tensors have at most 6 axes and a few hundred elements.
- No NumPy and no PyTorch in your file.

## Why this matters

`as_strided` is the general view constructor of PyTorch. Its `permute`, `transpose`, `diagonal`, and `unfold` each compute sizes and strides and end in a call of `as_strided`, as yours end in `_make_view`.

`unfold` is the sliding window: the frames of an audio signal, the patches of an image, the n-grams of a token sequence, all without copying an element. Such a view reads like any tensor, but PyTorch's documentation of `as_strided` warns that in-place operations on overlapping elements are undefined.
