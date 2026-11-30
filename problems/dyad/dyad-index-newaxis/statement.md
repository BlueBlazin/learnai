After this lesson `x[None]`, `x[..., 0]`, and `x[:, None, 1:]` work, a 0-d integer tensor can be used as an index, and `x[1, 2] = 5.0` writes one element through any view. This lesson is in the memory group and finishes basic indexing.

## What is already in your file

From the earlier lessons, this one uses:

- your `__getitem__` for integers and slices, with its two lines `raise NotImplementedError`;
- `_make_view(shape, strides, offset)`, which returns a new view whose `_base` is the root;
- `_has_tensor_index(index)`, which is true when an index holds a list, a tuple, or a tensor other than a 0-d int64 tensor;
- `item()`, which reads the one element of a tensor;
- `device.write(buffer, position, value)`, which casts the value to the buffer's dtype, and the storage's `_version`.

The three stubs of this lesson are at the end of your `Tensor` class, under the comment line `# ---- dyad-index-newaxis ----`.

## Mental model

Integers and slices each use up one axis. The two items of this lesson do not.

- **`None`** adds an axis of size 1 at its place and uses no axis of the tensor. The index on the new axis is always 0, so the address formula multiplies its stride by 0. The cells stay the same, and only the record grows.
- **`...`** stands for all the axes that the index does not name. It is how `x[..., 0]` reaches the last axis of a tensor of any rank.

A **write** of one element needs nothing new either. `x[index]` with an integer for every axis is a 0-d view, and its offset is the position of the element. Writing that cell changes what `x` and every other view of the storage read. The storage counts its writes in `_version`, so that code holding a view can tell that the cells under it have changed.

> [!CHECK `x` has shape `(2, 3, 4)`. What is the shape of `x[..., None, 0]`?]
> `(2, 3, 1)`. The index names one axis, with the integer `0`, so `...` stands for $3 - 1 = 2$ axes. `None` then adds an axis, and `0` removes axis 2. Counting `None` as if it named an axis makes `...` stand for one axis only, and the result comes out as `(2, 1, 4)`.

## Specification

```python
class Tensor:
    def _getitem_new_axes(self, index): ...
    def __index__(self): ...
    def __setitem__(self, index, value): ...
```

### `_getitem_new_axes(index)`

`index` is a tuple of basic items of which one or more are `None` or `...`. In your `__getitem__`, replace the line for these items with `return self._getitem_new_axes(index)`. The result is `self[index]`: a new view of the same storage whose `_base` is the root, also when the record does not change. `x[...]` is a new view of `x` and never `x` itself.

The items are applied left to right, each to the next axis of `self` that has not been used.

| item | shape | strides | uses an axis |
|---|---|---|---|
| integer, slice | as in the previous lesson | as in the previous lesson | yes |
| `None` | a new axis of size 1 | see below | no |
| `...` | the axes it stands for, unchanged | unchanged | those axes |

Axes that no item reaches are kept unchanged at the end.

**`None`.** The new axis gets the stride PyTorch gives it: `size * stride` of the axis of `self` that the next integer or slice would use, or 1 when no axis is left. The numbers are those of `self`, before any item changes them. The address formula never uses this stride. The next lesson explains the choice, and until then it only has to match.

**`...`.** The first `...` stands for `ndim` minus the number of integers and slices in the index. `None` names no axis and does not count. A second `...` stands for no axes.

**Errors.** More integers and slices than `ndim` raise `IndexError`. An integer out of range and a step below 1 raise as they did in the previous lesson.

### `__index__()`

Python calls `__index__` when an object is used where an integer is required, and `operator.index(item)` calls it too. The rule is PyTorch's: a tensor with exactly one element whose dtype is int64 or bool returns that element as an `int`, whatever its number of axes. A float tensor, or any other number of elements, raises `TypeError`.

With it, `[10, 20, 30][dd.tensor(1)]` is `20` and `x[dd.tensor(1)]` is `x[1]`. Inside `x[...]` only a 0-d int64 tensor reaches this path, because `_has_tensor_index` sends every other tensor to a later lesson.

### `__setitem__(index, value)`

`__setitem__` writes in this lesson in exactly one situation: `index` is a basic index, the view `self[index]` is 0-d, and `value` is a Python number. Then write `value` at that view's offset with the device's `write` and raise the storage's `_version` by 1. The device casts the value, so `2.7` written into an int64 tensor is stored as `2`. An index that is out of range raises `IndexError`, writes nothing, and leaves `_version` alone.

Every other call belongs to a later lesson. For now it raises `NotImplementedError`, writes nothing, and leaves `_version` alone:

- `_has_tensor_index(index)` is true: the lesson `dyad-index-put`. Test this first, before `self[index]`.
- `value` is a tensor: the lesson `dyad-inplace` copies it into the view.
- `self[index]` has one or more axes, as in `x[0] = 1.0` on a matrix: `dyad-inplace` fills the view. The number of axes decides, not the number of elements, so `x[:1] = 1.0` on a vector of length 1 is this path too.

Write each of the three as one line, `raise NotImplementedError`. Those lessons ask you to replace exactly those lines.

## Example

`x` is the tensor of the previous lesson: int64, shape `(2, 3, 4)`, elements `0` to `23`, offset 0, strides `(12, 4, 1)`.

| expression | offset | shape | strides |
|---|---|---|---|
| `x[None]` | 0 | `(1, 2, 3, 4)` | `(24, 12, 4, 1)` |
| `x[:, None]` | 0 | `(2, 1, 3, 4)` | `(12, 12, 4, 1)` |
| `x[..., 0]` | 0 | `(2, 3)` | `(12, 4)` |
| `x[None, ..., None]` | 0 | `(1, 2, 3, 4, 1)` | `(24, 12, 4, 1, 1)` |
| `x[1, None, ::2]` | 12 | `(1, 2, 4)` | `(12, 8, 1)` |

The last row, as far as the new item:

1. **The integer `1` on axis 0.** The offset becomes 12 and the axis is removed.
2. **`None`.** The next item would use axis 1 of `x`, which has size 3 and stride 4. The new axis has size 1 and stride $3 \cdot 4 = 12$.

The slice `::2` and the copy of the last axis are left to you. Then work out `x[1, ..., None, 1:]` before you run it: the first public case has it.

```python
v = x[1, ::2, 1:]       # offset 13, shape (2, 3), strides (8, 1)
v[1, -1] = 99           # element (1, 2) of v is cell 13 + 1*8 + 2*1 = 23
x[1, 2, 3].item()       # 99
x._version              # 1
```

## Constraints

- Views are compared with PyTorch 2.15 exactly: shape, strides, offset, values, shared storage, and `_base`.
- Tests index tensors built directly with unusual strides and offsets, and index views of views.
- An index has at most one `...`, or a second one with no integer or slice after it. PyTorch's answer for `x[..., 0, ..., 1]` comes from the way it counts axes internally, and the reference does not copy it.
- `__index__` is tested on 0-d int64 tensors, which must work, and on float tensors and tensors with two or more elements, which must raise `TypeError`.
- The calls that a later lesson handles may raise `NotImplementedError` with nothing written, or give PyTorch's result. Tests accept both, because this lesson's cases are rerun on your later files. The values written there go to views of two or more elements.
- No NumPy and no PyTorch in your file.

## Why this matters

`x[None]` and `x[:, None]` are how PyTorch code lines shapes up for broadcasting: a vector of length `T` becomes `(1, T)` or `(T, 1)` for the price of one more entry in the record. `x[..., -1]` takes the last feature of a tensor of any rank.

`_base` and `_version` are how PyTorch's autograd keeps views safe. Every view of a storage shares one version counter, and a backward pass that needs a value saved earlier checks that the counter has not moved since. The `nabla` module builds on the same two fields.
