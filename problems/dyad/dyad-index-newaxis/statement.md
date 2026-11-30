After this lesson `x[None]`, `x[..., 0]`, and `x[:, None, 1:]` work, and a one-element integer tensor can stand wherever Python wants an integer. This lesson is in the memory group and finishes basic indexing.

## What is already in your file

From the earlier lessons, this one uses:

- your `__getitem__` for integers and slices, with its two lines `raise NotImplementedError`;
- `_make_view(shape, strides, offset)`, which returns a new view whose `_base` is the root;
- `_has_tensor_index(index)`, which is true when an index holds a list, a tuple, a Python bool, or a tensor other than a 0-d int64 tensor;
- `item()`, which reads the one element of a tensor;
- your `__setitem__`, which builds its view with `self[index]`.

Search the file for the comment line `# ---- dyad-index-newaxis ----`: the stubs sit under it in one place, and the line to replace in `__getitem__` ends in `# dyad-index-newaxis`.

## Mental model

Integers and slices each use up one axis. The two items of this lesson do not.

- **`None`** adds an axis of size 1 at its place and uses no axis of the tensor. The index on the new axis is always 0, so the address formula multiplies its stride by 0. The cells stay the same, and only the record grows.
- **`...`** stands for all the axes that the index does not name. It is how `x[..., 0]` reaches the last axis of a tensor of any rank.

Neither item moves the offset or touches a cell. Both only change how many axes the record has and which axis the next integer or slice is applied to.

> [!CHECK `x` has shape `(2, 3, 4)`. What is the shape of `x[..., None, 0]`?]
> `(2, 3, 1)`. The index names one axis, with the integer `0`, so `...` stands for $3 - 1 = 2$ axes. `None` then adds an axis, and `0` removes axis 2. Counting `None` as if it named an axis makes `...` stand for one axis only, and the result comes out as `(2, 1, 4)`.

## Specification

```python
class Tensor:
    def _getitem_new_axes(self, index): ...
    def __index__(self): ...
```

### `_getitem_new_axes(index)`

`index` is a tuple of basic items of which one or more are `None` or `...`. In your `__getitem__`, replace the line for these items with `return self._getitem_new_axes(index)`. The result is `self[index]`: a new view of the same storage whose `_base` is the root, also when the record does not change. `x[...]` is a new view of `x` and never `x` itself.

The items are applied left to right, each to the next axis of `self` that has not been used.

| item | shape | strides | uses an axis |
|---|---|---|---|
| integer, slice | as before | as before | yes |
| `None` | a new axis of size 1 | see below | no |
| `...` | the axes it stands for, unchanged | unchanged | those axes |

Axes that no item reaches are kept unchanged at the end.

**`None`.** The new axis gets the stride PyTorch gives it: `size * stride` of the axis of `self` that the next integer or slice would use, or 1 when no axis is left. The numbers are those of `self`, before any item changes them. The address formula never uses this stride. The next lesson explains the choice, and until then it only has to match.

**`...`.** The first `...` stands for `ndim` minus the number of integers and slices in the index. `None` names no axis and does not count. A second `...` stands for no axes.

**Errors.** More integers and slices than `ndim` raise `IndexError`. An integer out of range and a step below 1 raise as they do without `None` and `...`.

**Writing.** Your `__setitem__` needs no change. It builds its view with `self[index]`, so `x[1, ..., -1] = 4.5` on a matrix now writes one element.

### `__index__()`

Python calls `__index__` when an object is used where an integer is required, and `operator.index(item)` calls it too. The rule is PyTorch's: a tensor with exactly one element whose dtype is int64 or bool returns that element as an `int`, whatever its number of axes. A float tensor, or any other number of elements, raises `TypeError`.

With it, `[10, 20, 30][dd.tensor(1)]` is `20` and `x[dd.tensor(1)]` is `x[1]`. As an index item only a 0-d int64 tensor reaches this path, because `_has_tensor_index` sends every other tensor to a later lesson. The bounds of a slice are different: Python calls `__index__` on them itself, so `x[dd.tensor([1]):]` is `x[1:]`.

## Example

`x` is the tensor of the lesson on indexing: int64, shape `(2, 3, 4)`, elements `0` to `23`, offset 0, strides `(12, 4, 1)`.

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
import operator

operator.index(dd.tensor([[2]]))    # 2: one element, any number of axes
operator.index(dd.tensor(True))     # 1
x[dd.tensor([1]):].shape            # (1, 3, 4)
operator.index(dd.tensor(2.0))      # TypeError
```

## Constraints

- Views are compared with PyTorch 2.15 exactly: shape, strides, offset, values, shared storage, and `_base`.
- Tests index tensors built directly with unusual strides and offsets, and index views of views.
- An index has at most one `...`, or a second one with no integer or slice after it. PyTorch's answer for `x[..., 0, ..., 1]` comes from the way it counts axes internally, and the reference does not copy it.
- `__index__` is called through `operator.index`, a list index, and slice bounds. One-element int64 and bool tensors of any rank must work. Float tensors, empty tensors, and tensors with two or more elements must raise `TypeError`.
- No NumPy and no PyTorch in your file.

## Why this matters

`x[None]` and `x[:, None]` are how PyTorch code lines shapes up for broadcasting: a vector of length `T` becomes `(1, T)` or `(T, 1)` for the price of one more entry in the record. `x[..., -1]` takes the last feature of a tensor of any rank.

`__index__` is why a tensor works in ordinary Python code. `tokens[lengths.argmax()]` on a list, `range(n)[k]`, and `x[:k]` all accept a one-element integer tensor in PyTorch, with no call of `.item()`.
