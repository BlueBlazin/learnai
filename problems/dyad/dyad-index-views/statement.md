After this lesson `x[1]`, `x[:, 1:3]`, `x[..., ::2]`, and `x[None]` work, and each returns a view: a second tensor over the same storage, made without reading or copying an element. Writing one element through a view changes the tensor it came from. This is lesson 2 of 16, in the memory group.

## What is already in your file

From lesson 1, this lesson uses:

- the record of a `Tensor`: `_storage`, `shape`, `_strides`, `_offset`, and `_base`, which has been `None` so far;
- `Tensor(storage, shape, strides, offset)`, which lays a tensor over a storage and checks nothing;
- `item()`, to read the element of a 0-d tensor;
- `device.write(buffer, position, value)` and the storage's `_version`.

The four stubs of this lesson are at the end of your `Tensor` class, under the comment line `# ---- dyad-index-views ----`.

Two given helpers matter now. `_has_tensor_index(index)` tells whether an index tuple holds a list or an index tensor, which is the indexing of lesson 13 and not of this one. Every tensor in an index is an index tensor except a 0-d int64 tensor, which acts as an integer. `Tensor.__repr__` already prints any view your code returns.

## Mental model

The record of a tensor says which cells of the storage it covers: start at the offset, and for each axis take `shape[d]` steps of `strides[d]` cells. A **view** is another record over the same storage. Basic indexing never needs anything else, because what an index selects is again a regular grid of cells:

- An **integer** `i` on an axis fixes that index. Every element that remains has the term `i * stride` in its address, so that term moves into the offset and the axis disappears.
- A **slice** `start:stop:step` on an axis keeps the indices `start, start + step, ...`. The first one moves the offset by `start * stride`. Going from one kept index to the next crosses `step` old indices, so the stride becomes `stride * step`.
- **`None`** adds an axis of size 1. Its index is always 0, so the address formula never uses its stride.

![Each frame applies one item of `x[1, ::2, 1:]` and shows the record and the cells it covers.](assets/index-to-view.svg)

The view and the tensor it came from are two records over one storage, and neither is the "real" one. A write through either changes the cell that both read.

> [!CHECK `x` has offset 0, shape `(2, 3, 4)`, and strides `(12, 4, 1)`. What are the offset, shape, and strides of `x[:, 1:, ::2]`?]
> Offset 4, shape `(2, 2, 2)`, strides `(12, 4, 2)`. The slice `1:` starts at index 1 of an axis whose stride is 4, so it moves the offset by $1 \cdot 4$ cells, not by 1. The slice `::2` keeps the offset and doubles the stride of its axis. An offset of 1 comes from adding the start without the stride, which is right only on the last axis of a contiguous tensor.

## Specification

```python
class Tensor:
    def _make_view(self, shape, strides, offset): ...
    def __getitem__(self, index): ...
    def __index__(self): ...
    def __setitem__(self, index, value): ...
```

### `_make_view(shape, strides, offset)`

Returns a tensor over the storage of `self` with the given record. It checks nothing. Its `_base` is the tensor that owns the storage: `self` when `self._base` is `None`, otherwise `self._base`.

`_base` therefore always points at the root, never at an intermediate view. For `v = x[1][::2]`, `v._base` is `x`, not `x[1]`. PyTorch does the same. A tensor's `_base` is `None` exactly when it was not made as a view.

Every later lesson that returns a view calls `_make_view`. Keep its name and meaning.

### `__getitem__(index)`

`index` is one item or a tuple of items. The items are applied left to right, each to the next axis of `self` that has not been used. The result is `self._make_view(...)` with the record below. Indexing always returns a new tensor object whose `_base` is the root, also when the record does not change: `x[...]`, `x[()]`, and `x[:]` are new views of `x`, as in PyTorch, and never `x` itself.

| item | offset | shape | strides | uses an axis |
|---|---|---|---|---|
| integer `i` | `+ i * stride` | axis removed | axis removed | yes |
| slice | `+ start * stride` | `len(range(start, stop, step))` | `stride * step` | yes |
| `None` | unchanged | a new axis of size 1 | see below | no |
| `...` | unchanged | the axes it stands for, unchanged | unchanged | those axes |

Axes that no item reaches are kept unchanged at the end.

**Integers.** A negative `i` means `i + size`. An `i` outside `[-size, size - 1]` raises `IndexError`, as in PyTorch: `index 3 is out of bounds for dimension 1 with size 3`. A 0-d int64 tensor is accepted as an integer (see `__index__`). A float raises `IndexError`. A Python `bool` is where `dyad` leaves PyTorch: PyTorch reads `x[True]` as a mask and returns shape `(1, ...)`, and the reference raises `IndexError` for it, so that it never silently means `x[1]`.

**Slices.** `start`, `stop`, and `step` are resolved against the size of the axis the way Python resolves them for a list of that length: missing parts get their defaults, negative values count from the end, and values beyond the ends are clamped. `slice.indices(size)` returns the three resolved numbers. A step below 1 raises `ValueError`. PyTorch has no negative strides, so `x[::-1]` is an error and not a reversed view. An empty slice is not an error: `x[:, 5:]` on an axis of size 3 resolves to `start = stop = 3`, the axis gets size 0, and the offset still moves by `3 * stride`.

**`None`.** The new axis gets the stride PyTorch gives it: `size * stride` of the axis of `self` that the next item would use, or 1 when no axis is left. For `x` above, `x[None]` has strides `(24, 12, 4, 1)` and `x[:, None]` has `(12, 12, 4, 1)`. The address formula never uses this number. Lesson 3 explains the choice, and until then it only has to match.

**`...`.** The first `...` stands for all the axes that no integer or slice in the index names: `ndim` minus the number of integers and slices. `None` names no axis and does not count. A second `...` stands for no axes. With `x` of shape `(2, 3, 4)`, `x[..., 0]` is `x[:, :, 0]` and `x[None, ..., None]` has shape `(1, 2, 3, 4, 1)`.

**Too many.** More integers and slices than `ndim` raise `IndexError` (`too many indices for tensor of dimension 3`).

**Not in this lesson.** When `_has_tensor_index(index)` is true, the index holds a list or an index tensor. Raise `NotImplementedError` on that path, before anything else. Lesson 13 (`dyad-index-tensors`) replaces the line.

### `__index__()`

Python calls `__index__` when an object is used where an integer is required. The rule is PyTorch's: a tensor with exactly one element whose dtype is int64 or bool returns that element as an `int`, whatever its number of axes, and a float tensor or any other number of elements raises `TypeError`. So `[10, 20, 30][dd.tensor([1])]` is `20`. Inside `x[...]` only a 0-d int64 tensor reaches this path, because `_has_tensor_index` sends every other tensor to lesson 13: `x[dd.tensor(1)]` is `x[1]`. `operator.index(item)` turns an `int` or such a tensor into an `int` and raises `TypeError` for anything else. The starter does not import `operator`.

### `__setitem__(index, value)`

`__setitem__` writes in this lesson in exactly one situation: `index` is a basic index, the view `self[index]` is 0-d, and `value` is a Python number. Then write `value` at that view's offset with the device's `write` and raise the storage's `_version` by 1. The device casts the value to the dtype, so `2.7` written into an int64 tensor is stored as `2`. An index that is out of range raises `IndexError` and writes nothing.

Every other call belongs to a later lesson. For now it raises `NotImplementedError`, writes nothing, and leaves `_version` alone:

- `_has_tensor_index(index)` is true: lesson 13. Test this first, before `self[index]`.
- `value` is a tensor: lesson 10 (`dyad-inplace`) copies it into the view.
- `self[index]` has one or more axes, as in `x[0] = 1.0` on a matrix: lesson 10 fills the view. In the reference the number of axes decides, not the number of elements, so `x[:1] = 1.0` on a vector of length 1 is this path too. Tests use views with two or more elements here, because writing the one cell of a one-element view gives the result the fill will give.

Write each of the three as one line, `raise NotImplementedError`. Lessons 10 and 13 open with your file and ask you to replace exactly those lines.

## Example

`x` is an int64 tensor of shape `(2, 3, 4)` whose elements are `0` to `23` in row-major order, so each element equals its storage position. Its record is offset 0, strides `(12, 4, 1)`.

```python
x = dd.tensor([[[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]],
               [[12, 13, 14, 15], [16, 17, 18, 19], [20, 21, 22, 23]]])
```

| expression | offset | shape | strides |
|---|---|---|---|
| `x[1]` | 12 | `(3, 4)` | `(4, 1)` |
| `x[1, 2]` | 20 | `(4,)` | `(1,)` |
| `x[:, 1:3]` | 4 | `(2, 2, 4)` | `(12, 4, 1)` |
| `x[:, ::2]` | 0 | `(2, 2, 4)` | `(12, 8, 1)` |
| `x[1, ::2, 1:]` | 13 | `(2, 3)` | `(8, 1)` |

The last row, one item at a time (Figure 1 shows the cells):

1. **Start** from the record of `x`: offset 0, shape `(2, 3, 4)`, strides `(12, 4, 1)`.
2. **The integer `1` on axis 0.** The offset becomes $0 + 1 \cdot 12 = 12$ and the axis is removed. What is left has shape `(3, 4)` and strides `(4, 1)`.
3. **The slice `::2` on axis 1** (size 3, stride 4). It resolves to `start = 0`, `stop = 3`, `step = 2`. The offset stays $12 + 0 \cdot 4 = 12$, the size becomes `len(range(0, 3, 2)) = 2`, and the stride becomes $4 \cdot 2 = 8$.
4. **The slice `1:` on axis 2** (size 4, stride 1). It resolves to `start = 1`, `stop = 4`, `step = 1`. The offset becomes $12 + 1 \cdot 1 = 13$, the size `len(range(1, 4)) = 3`, and the stride stays 1.

The view is offset 13, shape `(2, 3)`, strides `(8, 1)`. The address formula of lesson 1 reads it as `[[13, 14, 15], [21, 22, 23]]`, and `tolist()` needed no change to do so.

```python
v = x[1, ::2, 1:]
v._base is x            # True
x[1][::2][:, 1:]._base is x   # True: the root, not x[1][::2]

v[1, -1] = 99           # element (1, 2) of v is cell 13 + 1*8 + 2*1 = 23
x[1, 2, 3].item()       # 99
x._version              # 1
```

## Constraints

- Views are compared with PyTorch 2.15 exactly: shape, strides, offset, values, shared storage, and `_base`.
- Tests index tensors built directly with unusual strides and offsets, and index views of views.
- Tensors have at most 4 axes and a few hundred elements.
- A Python `bool` or a string as an index item is not tested.
- `__index__` is tested on 0-d int64 tensors, which must work, and on float tensors and tensors with two or more elements, which must raise `TypeError`.
- No NumPy and no PyTorch in your file.

## Why this matters

In PyTorch, `x[:, 0]`, `x[..., -1]`, and `x[::2]` are views. Taking the last time step of a `(B, T, D)` tensor or a column of a weight matrix allocates a record of a few integers, whatever the size of the tensor. The cost of that speed is aliasing: `x[0].zero_()` clears part of `x`, and a view keeps the whole storage alive even when it covers one element of it.

`_base` and `_version` are how PyTorch's autograd keeps this safe. Every view of a storage shares one version counter, and a backward pass that needs a value saved earlier checks that the counter has not moved since. The `nabla` module builds on the same two fields.
