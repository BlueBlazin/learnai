## The idea

A tensor's record describes a regular grid of storage cells: a start, and a fixed step per axis. Fixing an index on one axis, or keeping every `step`-th index from `start`, selects cells that again form a regular grid. So the result of basic indexing can always be written as a new record over the same storage, and no element has to be read.

The arithmetic follows from the address formula. Take the term of one axis, $i \cdot s$, where $s$ is its stride.

- An integer fixes $i$. The term is a constant, and constants of an address belong in the offset.
- A slice replaces $i$ by $\text{start} + k \cdot \text{step}$ for a new index $k$. The term becomes $\text{start} \cdot s + k \cdot (\text{step} \cdot s)$: a constant for the offset, and a new stride $\text{step} \cdot s$ for $k$.

The invariant to hold on to: after every item, the triple (offset, shape, strides) reads exactly the cells that the items so far select.

## Reference solution (Python)

```python
def _make_view(self, shape, strides, offset):
    view = Tensor(self._storage, shape, strides, offset)
    view._base = self if self._base is None else self._base
    return view
```

A view of a view takes its parent's `_base`, so the chain never grows: every view points straight at the tensor that owns the storage.

```python
def __getitem__(self, index):
    index = index if isinstance(index, tuple) else (index,)
    if _has_tensor_index(index):
        return self._getitem_tensors(index)  # dyad-index-tensors
    specified = sum(1 for item in index if item is not None and item is not Ellipsis)
    if specified > self.ndim:
        raise IndexError(f"too many indices for tensor of dimension {self.ndim}")
    shape, strides, offset = [], [], self._offset
    d = 0  # the next axis of self that an index item consumes
    expanded = False
    for item in index:
        if item is None:
            shape.append(1)
            strides.append(self.shape[d] * self._strides[d] if d < self.ndim else 1)
        elif item is Ellipsis:
            skipped = 0 if expanded else self.ndim - specified
            shape.extend(self.shape[d : d + skipped])
            strides.extend(self._strides[d : d + skipped])
            d += skipped
            expanded = True
        elif isinstance(item, slice):
            if item.step is not None and item.step < 0:
                raise ValueError("step must be greater than zero")
            start, stop, step = item.indices(self.shape[d])
            offset += start * self._strides[d]
            shape.append(len(range(start, stop, step)))
            strides.append(self._strides[d] * step)
            d += 1
        else:
            ...  # an integer: check the range, then
            offset += (i % size) * self._strides[d]
            d += 1
    shape.extend(self.shape[d:])
    strides.extend(self._strides[d:])
    return self._make_view(shape, strides, offset)
```

Three things carry the function.

- **One counter, `d`**, is the next axis of `self` not yet used. Integers and slices advance it, `None` does not, and `...` advances it by the number of axes it stands for. Everything from `d` on is copied at the end.
- **`specified`** is counted before the walk, over the whole index. It decides both how many axes `...` stands for and whether there are too many indices. `None` is left out of the count because it names no axis of `self`.
- **`slice.indices(size)`** does all the clamping, including the cases that are easy to get wrong by hand: `x[5:]` on an axis of size 3 resolves to `(3, 3, 1)`, so the size is 0 and the offset moves by `3 * stride`, which is what PyTorch reports. It also raises `ValueError` for a step of 0.

`__setitem__` for one element adds nothing new. `self[index]` is a 0-d view, its offset is the position of the element, and the write goes to the device:

```python
target = self[index]
storage = self._storage
storage.device.write(storage.buffer, target._offset, value)
storage._version += 1
```

The version number lives on the storage, so the base and every view see the same count.

## Common mistakes

- **Adding the start without the stride** (`slice_start_unscaled`). `x[:, 1:]` must move the offset by `1 * 4`, the stride of axis 1. Adding 1 is right on the last axis of a contiguous tensor and nowhere else, which is why tests on vectors pass.
- **A step that changes the size but not the stride** (`step_not_in_stride`). The shape of `x[:, ::2]` comes out right, `(2, 2, 4)`, and the values are rows 0 and 1 where they should be rows 0 and 2.
- **An integer that keeps its axis** (`integer_keeps_axis`). `x[1]` has shape `(3, 4)`. Shape `(1, 3, 4)` is `x[1:2]`.
- **A negative index used as it is** (`negative_index_not_wrapped`). `x[-1]` then moves the offset backward by one stride. In Python a negative position in the buffer is legal, so the read succeeds and returns the wrong cell.
- **Counting `None` when sizing `...`** (`ellipsis_counts_none`). In `x[..., None]` the ellipsis stands for all three axes. Subtracting the number of other items, `None` included, gives two, and the new axis lands before the last axis instead of after it.
- **Stride 1 for the axis `None` adds** (`none_stride_one`). The values are right, since that stride is never used. The record still differs from the one PyTorch reports, and `stride()` is part of what a tensor is compared on.
- **Accepting a negative step** (`negative_step_accepted`). The arithmetic works with a negative stride, and NumPy allows it. PyTorch's strides are never negative, and every kernel of this library may rely on that.
- **Returning a copy** (`returns_copy`). The values match, and a write through the result no longer reaches the base.
- **`_base` set to the parent** (`base_is_parent`). `x[1][::2]._base` must be `x`. A chain of parents would keep every intermediate view alive and would make "which tensor owns this storage" a walk instead of a field.
- **A write that does not raise `_version`** (`version_not_raised`). Nothing reads the counter yet. Lesson 10 and the `nabla` module do.

## Complexity

`__getitem__` does a constant amount of work per index item and per axis: $O(\text{ndim})$ time and memory, independent of the number of elements. Writing one element is the same plus one device write.

## In the wild

In PyTorch, `x[index]` from Python is `THPVariable_getitem` in `torch/csrc/autograd/python_variable_indexing.cpp`. Its `applySlicing` hands each item to `handleDimInMultiDimIndexing` in `aten/src/ATen/TensorIndexing.h`. Compare the pair with your `__getitem__`.

- **The same.** The specified items are counted first, and more of them than the rank raises "too many indices for tensor of dimension". The items are then walked with a running axis. An integer goes to `applySelect` and on to `select`, a slice to `applySlice` and on to `slice`, `None` to `unsqueeze`, and an ellipsis advances the axis by the tensor's rank minus the number of specified items. The arithmetic is in `aten/src/ATen/native/TensorShape.cpp` and is yours line for line. `select` computes `storage_offset + index * strides[dim]` and erases `dim` from the sizes and strides. `slice` computes `storage_offset + start_val * strides[dim]`, then `strides[dim] *= step`, and the size `(len + step - 1) / step`, which is `len(range(start, stop, step))`. `applySlice` is also where "step must be greater than zero" is raised.
- **Different.** PyTorch does not fold the items into one record. Each item calls a view operator that returns a tensor, built with `as_strided`, and the next item indexes that tensor. `x[1, ::2, 1:]` makes three tensors where yours makes one. `applySlice` skips the common no-op: a slice that covers its whole axis with step 1 returns the tensor it was given. If nothing at all was sliced, `THPVariable_getitem` ends with `at::alias`, so that `x[...]` is still a new tensor object, as it is in your library.

Building the result from existing operators means `select`, `slice`, and `unsqueeze` are the only places that know the stride arithmetic, and indexing needs none of its own. The price is a few short-lived tensor objects per index expression.

The root rule for `_base` is in `torch/csrc/autograd/variable.cpp`. When a view is made from a tensor that is itself a view, `ViewInfo::chain` builds the new view's record, and it returns `ViewInfo(base_, ...)` with the `base_` of the existing record. The tensor being indexed is used to compose the view functions and is not stored.
