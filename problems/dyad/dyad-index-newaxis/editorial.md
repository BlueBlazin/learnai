## The idea

`None` and `...` are bookkeeping about axes, and neither touches a cell. `None` puts a size of 1 into the shape. `...` says how many axes to step over. Once both are resolved, what is left is an index of integers and slices, and your `__getitem__` already turns that into a view.

The invariant is the one of that function: after every item, the offset, shape, and strides read exactly the cells that the items so far select. An axis of size 1 only ever has index 0, so its stride is multiplied by 0 in every address. Any number would read the same cells. The record must still carry the number PyTorch chooses, because `stride()` is part of what a tensor is.

## Reference solution (Python)

```python
def _getitem_new_axes(self, index):
    named = sum(1 for item in index if item is not None and item is not Ellipsis)
    if named > self.ndim:
        raise IndexError(f"too many indices for tensor of dimension {self.ndim}")
    shape, strides, plain = [], [], []
    d = 0  # the next axis of self that an index item consumes
    expanded = False
    for item in index:
        if item is None:
            shape.append(1)
            strides.append(self.shape[d] * self._strides[d] if d < self.ndim else 1)
            plain.append(slice(None))
        elif item is Ellipsis:
            skipped = 0 if expanded else self.ndim - named
            shape.extend(self.shape[d : d + skipped])
            strides.extend(self._strides[d : d + skipped])
            plain.extend([slice(None)] * skipped)
            d += skipped
            expanded = True
        else:
            shape.append(self.shape[d])
            strides.append(self._strides[d])
            plain.append(item)
            d += 1
    shape.extend(self.shape[d:])
    strides.extend(self._strides[d:])
    return self._make_view(shape, strides, self._offset)[tuple(plain)]
```

The function works in two steps. The loop widens `self`: it builds a view that has one extra axis of size 1 for each `None` and is otherwise `self`. In the same pass it writes `plain`, the index that is left to apply to that view: `:` for each `None` and for each axis under `...`, and the item itself for an integer or a slice. The last line applies `plain` with the `__getitem__` you already have, which now sees integers and slices only.

- **`named`** is counted before the walk, over the whole index. It decides how many axes `...` stands for and whether there are too many indices. `None` is left out of the count because it names no axis of `self`.
- **One counter, `d`**, is the next axis of `self` not yet used. Integers and slices advance it, `None` does not, and `...` advances it by the number of axes it stands for.
- **The stride of a new axis** is read from `self` at `d`: the size times the stride of the axis that the next integer or slice will use. Because the widened view is built before any slice is applied, a step on that axis does not change the number. `x[1, None, ::2]` gets 12 for the new axis, from size 3 and stride 4, and not 16.

The result is a view of a view, and `_make_view` gives both the root as `_base`. Indexing with `plain` always returns a new tensor, so `x[...]` is not `x`.

In `__getitem__`, the hand-off line becomes `return self._getitem_new_axes(index)`. The test above it stays.

```python
def __index__(self):
    if self.numel() != 1 or self.dtype.is_floating_point:
        raise TypeError("only integer tensors of a single element can be converted to an index")
    return int(self.item())
```

`__setitem__` is not touched. It builds its view with `self[index]`, so from this lesson on an index with `None` or `...` that selects one element can be written.

`__index__` is wider than what `__getitem__` lets through. `[10, 20, 30][dd.tensor([1])]` is 20, and `x[dd.tensor([1]):]` works, because Python calls `__index__` for a list index and for the bounds of a slice. `x[dd.tensor([1])]` is different: `_has_tensor_index` is true for it, and once the lesson on index tensors is written it selects row 1 as a tensor of shape `(1, ...)`, as in PyTorch.

## Common mistakes

- **Counting `None` when sizing `...`** (`ellipsis_counts_none`). In `x[..., None]` the ellipsis stands for all three axes. Subtracting the number of other items, `None` included, gives two, and the new axis lands before the last axis instead of after it.
- **Stride 1 for the axis `None` adds** (`none_stride_one`). The values are right, since that stride is never used. The record still differs from the one PyTorch reports, and `stride()` is part of what a tensor is compared on.
- **`__index__` for any one-element tensor** (`index_accepts_floats`). `int(self.item())` turns `1.0` and `2.5` into integers without complaint. PyTorch refuses a float tensor as an index, and so `[10, 20, 30][dd.tensor(2.5)]` must raise `TypeError`.
- **`__index__` for a 0-d int64 tensor only** (`index_only_0d_int64`). That is the one tensor `__getitem__` passes on as an item, so indexing with it works. `x[dd.tensor([1]):]`, `[10, 20, 30][dd.tensor([[2]])]`, and a bool tensor as a slice bound then raise `TypeError` where PyTorch returns a result.

## Complexity

`_getitem_new_axes` does a constant amount of work per index item and per axis: $O(\text{ndim})$ time and memory, independent of the number of elements. `__index__` reads one element.

## In the wild

PyTorch applies an index one item at a time in `handleDimInMultiDimIndexing` in `aten/src/ATen/TensorIndexing.h`, called from `applySlicing` in `torch/csrc/autograd/python_variable_indexing.cpp`. Compare it with your `_getitem_new_axes`.

- **The same.** `count_specified_dimensions` counts the items first and leaves out `None` and the ellipsis. The walk keeps a running axis. For an ellipsis it advances that axis by the tensor's rank minus the count. For `None` it calls `prev_dim_result.unsqueeze(*dim_ptr)` and advances by one. `unsqueeze` is where the stride comes from: it gives the new axis size times stride of the axis at that place, or 1 at the end, which is the number in your record.
- **Different.** PyTorch does not widen first and index afterward. Each item is applied to the result of the items before it, so `x[1, None, ::2]` is a `select`, then an `unsqueeze`, then a `slice`, and three tensors are made on the way. Your function builds one widened view and indexes it once. The records agree because the stride of the new axis is taken before the slice to its right changes the stride of that axis, in both.

PyTorch's walk also explains the constraint about two ellipses. It advances the running axis by the same amount at every ellipsis, so an integer after a second one is applied to an axis that may not exist.
