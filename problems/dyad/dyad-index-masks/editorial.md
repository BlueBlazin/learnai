## The idea

Indexing with a mask is indexing with index tensors that have not been computed yet. `mask.nonzero()` computes them: its rows are the indices of the true entries, so its columns are, axis by axis, the index tensors that select those entries. A list is a tensor that has not been built yet. This lesson builds both and hands the rewritten index to the code of the previous lesson.

The invariant: `view[items]`, with only int64 index tensors in `items`, selects exactly what `t[index]` selects. Every rule of the lesson is a way to keep that true: the $k$ columns of a mask stand where the mask stood, so they index the axes it covered, and a 0-d mask gets an axis to cover.

## Reference solution (Python)

```python
def _list_index(item, device):
    values = tensor(item, device=device)
    if values.dtype is bool:
        return values
    return tensor(item, dtype=int64, device=device)
```

`dd.tensor` infers bool only for a list of nothing but bools, which is PyTorch's test for "this list is a mask". The second call casts: a float is truncated, `True` becomes 1, and `[]` becomes an int64 tensor with no elements, where the first call made it float32.

```python
def _expand_masks(t, index):
    device = t._storage.device
    items = []
    for item in index:
        if isinstance(item, (list, tuple)):
            item = _list_index(item, device)
        elif isinstance(item, builtins.bool):
            item = tensor(item, device=device)
        items.append(item)

    def is_mask(item):
        return isinstance(item, Tensor) and item.dtype is bool

    def covered(item):  # the number of axes of t that an item indexes
        if item is None or item is Ellipsis:
            return 0
        return item.ndim if is_mask(item) else 1

    result, axis, expanded = [], 0, False
    for position, item in enumerate(items):
        if item is Ellipsis and not expanded:
            axis = t.ndim - sum(covered(later) for later in items[position:])
            expanded = True
        if not is_mask(item):
            result.append(item)
            axis += covered(item)
            continue
        _common_device(t, item)
        if axis < 0 or axis + item.ndim > t.ndim:
            raise IndexError(...)
        if item.ndim == 0:
            t = t.unsqueeze(axis)
            item = item.reshape(1)
        for k in range(item.ndim):
            if item.shape[k] != t.shape[axis + k]:
                raise IndexError(...)
        found = item.nonzero()
        result.extend(found[:, k] for k in range(item.ndim))
        axis += item.ndim
    return t, tuple(result)
```

The first loop turns lists and Python bools into tensors, so that the second sees one kind of mask. The second loop keeps `axis`, the axis of `t` that the next item indexes. A `...` moves it to the place that leaves room for the items after it. For a 0-d mask, `t` grows an axis at `axis` and the mask becomes a mask of shape `(1,)`, and from there the code is the same as for any mask: the sizes agree, `nonzero` is called once, and its one column is `[0]` or empty.

`found[:, k]` is a view of the `nonzero` result with a stride of $k$ columns. Nothing is copied, and the take kernel of the previous lesson reads it through its strides.

In `_split_index`, the hand-off line becomes `t, index = _expand_masks(t, index)`. The rest of the function runs on the rewritten pair, and `_checked_index` checks the elements of a list as it checks any index tensor.

## Common mistakes

- **A mask used as integers** (`mask_read_as_integers`, `bool_list_is_integers`). `True` is 1 in Python, so the code runs and returns elements 0 and 1, repeated. The check of the statement has this pair.
- **A mask of the wrong size accepted** (`mask_shape_not_checked`). A short mask then selects from the first elements of its axis, and nothing raises.
- **The wrong starting axis** (`none_counts_as_an_axis`, `mask_after_ellipsis_starts_early`). `None` uses no axis of `t`, and a `...` uses what is left over. A mask after either is laid over the wrong axes, which shows as an error about sizes that do agree.
- **`x[True]` as `x[1]`** (`bool_is_the_integer_one`). PyTorch never reads a bool as an integer in an index.
- **A 0-d mask without its axis** (`zero_d_mask_adds_no_axis`). `nonzero` of a 0-d mask has no columns, so the mask disappears from the index and `x[False]` returns all of `x`.
- **A float list refused** (`float_list_refused`), **an empty list left float32** (`empty_list_is_float`). A float tensor is no index. A list of floats is one, because PyTorch casts a list.
- **One `nonzero` per axis** (`mask_downloaded_per_axis`). The values are right and a mask with $k$ axes is downloaded $k$ times.

## Complexity

One download of the mask and one upload of its indices, $n \cdot k$ integers for $n$ true entries of a $k$-axis mask. After that the cost is the previous lesson's: two reductions and two reads per index tensor, and one `take` over the result.

## In the wild

Put `_expand_masks` beside `expandTensors` in PyTorch's `aten/src/ATen/native/IndexingUtils.h`, which replaces a mask in the list of index tensors by the columns of its `nonzero`.

- **The same rewrite, one level down.** PyTorch has no second code path for masks either. By the time its indexing kernel runs, the index holds integer tensors only, as yours does after this lesson.
- **Lists are read by the Python binding.** Your `_list_index` and the given `_index_tuple` stand for `THPVariable_getitem` in `torch/csrc/autograd/python_variable_indexing.cpp`, which turns the Python objects of an index into index tensors before the indexing code of ATen runs. A list becomes a tensor there, and a tensor passes through unchanged. That is why `x[[1.7]]` works and `x[dd.tensor([1.7])]` raises. The same file holds the warning PyTorch 2.15 prints for a list read as a tuple: "Using a non-tuple sequence for multidimensional indexing is deprecated".
- **Different: the device of the index.** PyTorch moves an index tensor that is on the CPU to the device of `x`. `dyad` raises `RuntimeError`, as it does for any two tensors on different devices, until the lesson Devices.
