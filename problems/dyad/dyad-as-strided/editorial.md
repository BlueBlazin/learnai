## The idea

A view is an offset, a shape, and strides over a storage, and that is all it is. Indexing, `permute`, `squeeze`, and `unsqueeze` each derived a new record from an old one. `as_strided` takes the record as given, so the only thing left to decide is whether the record is allowed. The invariant of the whole library is that the address formula never produces a position outside the storage, and with strides that are never negative the formula is largest at the last index:

$$
\text{last} = \text{offset} + \sum_d (\text{size}_d - 1) \cdot \text{stride}_d \; < \; \text{cells of the storage}.
$$

A new kind of view is then a derivation and nothing else. Write the address of one element of the view you want, and read the record off the result.

**Diagonal.** Element `k` is `self[k, k + offset]` for `offset >= 0`:

$$
\text{offset}_{\text{self}} + k \cdot s_1 + (k + \text{offset}) \cdot s_2
= (\text{offset}_{\text{self}} + \text{offset} \cdot s_2) + k \cdot (s_1 + s_2).
$$

The part without `k` is the new offset and the factor of `k` is the stride.

**Unfold.** Element `(w, j)` is element `w * step + j` of the axis, whose stride is `s`:

$$
\text{offset}_{\text{self}} + (w \cdot \text{step} + j) \cdot s
= \text{offset}_{\text{self}} + w \cdot (\text{step} \cdot s) + j \cdot s.
$$

The window axis has stride `step * s`, the axis inside a window has the old stride `s`, and the offset does not move. For `dd.arange(7).unfold(0, 3, 2)` that is offset 0 and strides `(2, 1)`, and for `x.unfold(0, 2, 1)` on the 3 by 4 `x` it is strides `(4, 1, 4)`. The remaining rows of the statement's table are `(1, 1)`, `(3, 1)`, and `(4, 2, 1)`. Nothing in the derivation asks whether two windows overlap. When `step < size` they do, and two indices then give the same position.

## Reference solution (Python)

```python
def as_strided(self, size, stride, storage_offset=None):
    size, stride = tuple(size), tuple(stride)
    offset = self._offset if storage_offset is None else storage_offset
    if len(size) != len(stride):
        raise RuntimeError(...)
    if any(s < 0 for s in stride):
        raise RuntimeError(...)
    if offset < 0:
        raise RuntimeError(...)
    if any(n < 0 for n in size):
        raise RuntimeError(...)
    if math.prod(size) > 0:
        last = offset + sum((n - 1) * s for n, s in zip(size, stride))
        if last >= self._storage.size:
            raise RuntimeError(...)
    return self._make_view(size, stride, offset)
```

The only things taken from `self` are its storage, its root, and its offset as a default. `math.prod(size) > 0` is the test for "has an element": the empty product is 1, so a 0-d view is checked, with `last` equal to its offset. A view with a size of 0 skips the check, as in PyTorch, because no index exists for which the formula could be evaluated. The sizes are tested one by one before that, because a product hides a negative size beside another negative one or beside a 0.

```python
def diagonal(self, offset=0, dim1=0, dim2=1):
    dim1, dim2 = _normalize_dim(dim1, self.ndim), _normalize_dim(dim2, self.ndim)
    if dim1 == dim2:
        raise RuntimeError(...)
    rows, columns = self.shape[dim1], self.shape[dim2]
    start = self._offset
    if offset >= 0:
        length = max(min(rows, columns - offset), 0)
        start += offset * self._strides[dim2] if length else 0
    else:
        length = max(min(rows + offset, columns), 0)
        start -= offset * self._strides[dim1] if length else 0
    rest = [d for d in range(self.ndim) if d not in (dim1, dim2)]
    return self.as_strided(
        [self.shape[d] for d in rest] + [length],
        [self._strides[d] for d in rest] + [self._strides[dim1] + self._strides[dim2]],
        start,
    )
```

The two branches are one idea seen from two sides. A positive offset starts `offset` columns in, so it shortens the columns available and moves the start along `dim2`. A negative one starts `-offset` rows down. The start is left alone when the length is 0. That is PyTorch's choice, and it also keeps the offset inside the storage for an offset far past the corner. The comparison of the axes comes after both are normalized, which is how `1` and `-1` of a matrix are caught.

```python
def unfold(self, dim, size, step):
    dim = _normalize_dim(dim, self.ndim)
    length = self.shape[dim] if self.ndim else 1
    if size < 0:
        raise RuntimeError(...)
    if size > length:
        raise RuntimeError(...)
    if step <= 0:
        raise RuntimeError(...)
    if self.ndim == 0:
        return self.as_strided((size,), (1,))
    shape, strides = list(self.shape), list(self._strides)
    shape[dim] = (length - size) // step + 1
    strides[dim] = self._strides[dim] * step
    return self.as_strided(shape + [size], strides + [self._strides[dim]])
```

The last window starts at the largest multiple of `step` that leaves room for `size` elements, which is where `(length - size) // step + 1` comes from. Both functions end in `as_strided` with the default bounds check still on. A correct record never trips it, and a wrong one fails there instead of reading a cell that is not its own.

## Common mistakes

- **An offset counted from the tensor** (`as_strided_offset_relative`). `x[1:].as_strided((2,), (1,), 1)` starts at cell 1 of the storage, which `x[1:]` does not even cover. Adding the tensor's own offset gives cell 5.
- **A default offset of 0** (`as_strided_default_offset_zero`). With no `storage_offset`, the view starts where the tensor starts. On a tensor that owns its storage the two agree, so only a call on a view tells.
- **No bounds check** (`as_strided_no_bounds_check`). In C this reads someone else's memory. In Python it is an `IndexError` from deep inside `tolist()`, far from the call that made the bad record.
- **A bounds check that counts elements** (`bounds_check_assumes_contiguous`). Comparing `offset + numel` with the storage size is right for a contiguous record only. It accepts `(2, 3)` with strides `(4, 2)` at offset 4 of a 12-cell storage, which reaches cell 12, and refuses five copies of the last cell through a stride of 0.
- **No check of the sign of a size or of the offset** (`as_strided_negative_unchecked`). `x.as_strided((2,), (1,), -1)` passes the bounds check, since its last element is cell 0, and then reads cells -1 and 0. In Python, index -1 is the last cell of the buffer, so the view reads without an error and shows the wrong cell. A size of -1 gives a tensor whose `numel()` is negative.
- **A bounds check on a view with no elements** (`bounds_check_on_empty`). `unfold` with `size = 0` and many empty slices go through `as_strided` with records whose strides and offset mean nothing. PyTorch accepts all of them.
- **Returning `self` for its own record** (`as_strided_unchanged_is_self`). The same rule as for indexing and `permute`: a view operation returns a new tensor object whose `_base` is the root.
- **The stride of one axis for the diagonal** (`diagonal_stride_first_axis`). With stride `s1` alone the view walks down the first column: `[0, 4, 8]` where the diagonal of the 3 by 4 `x` is `[0, 5, 10]`.
- **A negative offset moved along `dim2`** (`diagonal_negative_offset_wrong_axis`). `x.diagonal(-1)` starts one row down, at cell 4. Moving along the columns starts it at cell 1 and returns part of `x.diagonal(1)`.
- **A length that ignores the offset** (`diagonal_length_not_clamped`). `min(n1, n2)` is the length of the main diagonal. A shifted one is shorter, and the bounds check of `as_strided` is what reports the overrun.
- **The diagonal axis left in place** (`diagonal_axis_in_place`). For a matrix there is only one place to put it. With three or more axes PyTorch always appends it, so `z.diagonal(0, 0, 2)` on shape `(2, 3, 4)` has shape `(3, 2)`.
- **A copy** (`diagonal_copies`). The values match and `d[1] = -5` no longer reaches `x`.
- **Windows that do not overlap** (`unfold_windows_do_not_overlap`). Starting each window `size` elements after the last one is `unfold(dim, size, size)`. It ignores `step`, so `arange(7).unfold(0, 3, 2)` comes out with two windows where there are three.
- **`step` left out of the stride** (`unfold_step_not_in_stride`). The count of windows is right and consecutive windows start one element apart, so every window after the first holds the wrong elements.
- **The window axis first** (`unfold_window_axis_first`). The new axis is the last one. Putting it first gives `w[j, k]` where `w[k, j]` is meant: shape `(3, 5)` where `arange(7).unfold(0, 3, 1)` has `(5, 3)`.
- **A partial last window** (`unfold_keeps_partial_window`). Rounding the count up keeps a window that runs past the end of the axis. On the last axis of a contiguous tensor that reads into the next row, or past the storage.

## Complexity

All three are $O(\text{ndim})$ time and memory and independent of the number of elements. `unfold` with `step = 1` describes about `n * size` elements with a record of a few integers over `n` cells.

## In the wild

PyTorch's `as_strided` is `as_strided_tensorimpl` in `aten/src/ATen/native/TensorShape.cpp`. It takes the offset as `storage_offset_.value_or(self.storage_offset())` and calls `setStrided(result, size, stride, storage_offset)` from `aten/src/ATen/native/Resize.h`. Put that beside your `as_strided`.

- **The same.** `setStrided` calls `checkAsStridedArgs`, which requires `size.size() == stride.size()`, every stride to be 0 or more, with the message your statement quotes, and a `storage_offset` that is 0 or more, and then `checkInBoundsForStorage`. That function returns early when the view needs no storage at all, under the comment that a tensor with a 0 dimension may sit on a storage of any size, and otherwise compares what the record needs with what the storage has. `diagonal` and `unfold` in `TensorShape.cpp` are your functions nearly line for line. `diagonal` computes `diag_size` with the same two `max(min(...), 0)` expressions, skips the offset change when `diag_size == 0`, erases the two axes, pushes `diag_size` and `self.stride(dim1) + self.stride(dim2)`, and returns `self.as_strided(sizes, strides, storage_offset)`. `unfold` pushes `size` and the old stride, sets `sizes[d] = (sizes[d] - size) / step + 1` and `strides[d] *= step`, and returns `self.as_strided(sizes, strides)`. It handles a 0-d tensor the way yours does, with a maximum size of 1 and a pushed stride of 1.
- **Different.** PyTorch checks the bound in bytes. `checkInBoundsForStorage` asks `computeStorageNbytes` for the bytes that the sizes, strides, item size, and offset require and compares them with the bytes of the storage, which is why its error message speaks of an item size and of a storage of 192 for 24 int64 cells. A storage in PyTorch is untyped bytes (`x.untyped_storage()`), so the tensor's item size has to enter the check. Yours is typed, and counting cells is exact. PyTorch has no check that names a negative size in `as_strided`. Its error for `(-1,)` is `Storage size calculation overflowed`, and with a size of 0 beside the negative one PyTorch 2.15 fails with an internal `SystemError`. Your check is one line and has no such corner. In `unfold`, PyTorch tests `size >= 0` itself, before the maximum size; yours may leave a negative size to `as_strided`, which refuses it.

The largest thing that is the same is the shape of the code. PyTorch's `permute`, `transpose`, `diagonal`, and `unfold` are each a few lines that compute sizes and strides and hand them to `as_strided`, and the one function `setStrided` is where a record is checked against the storage. Your `_make_view` and `as_strided` are that pair.
