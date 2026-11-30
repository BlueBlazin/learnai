After this lesson `x[index]` takes bool masks and lists: `x[x > 0]`, `x[[0, 2]]`, and a Python bool as an index item. You add no kernel and no arithmetic. A mask or a list is rewritten into the int64 index tensors of the previous lesson, which does the rest. This lesson is in the computing group.

## What is already in your file

- Your `_split_index(t, index)`, which begins by raising `NotImplementedError` when the given `_is_mask_or_list` finds a bool mask, a Python bool, a list, or a tuple among the items.
- `nonzero()` from the lesson on `where`: an int64 tensor of shape `(n, k)` with one row per true element of a `k`-axis mask, in row-major order. It downloads the mask once.
- `dd.tensor(data, dtype=..., device=...)`, `unsqueeze`, `reshape`, and `_common_device`.
- The given `_index_tuple`, which reads the index before your code sees it: `x[[0, 2]]` arrives as the one-item tuple `([0, 2],)`, and `x[[0, [1, 2]]]` as `(0, [1, 2])`, by PyTorch's rule for a list as the whole index.

Search the file for the comment line `# ---- dyad-index-masks ----`: the stubs sit under it in one place. One more line is yours: in `_split_index`, replace `raise NotImplementedError  # dyad-index-masks` with `t, index = _expand_masks(t, index)`.

## Mental model

**A mask is index tensors.** A bool mask with $k$ axes lies over $k$ axes of `x` of the same sizes and selects the elements under its true entries, in row-major order. The indices of those entries are what `mask.nonzero()` returns: one row per true entry, one column per axis. Column `c` is an int64 index tensor for the mask's axis `c`. So `x[mask]` is `x[i0, ..., ik]` with the $k$ columns, which are adjacent and have one shape `(n,)`: the $k$ axes are replaced by one axis of size $n$.

**The cost.** The shape of the result depends on how many entries are true, which no record knows. The mask has to come to the host before the result can be allocated. That download, inside `nonzero`, is the only one in indexing.

**A list is a tensor.** A list or a tuple inside the index stands for the tensor `dd.tensor` would make of it, with two rules of PyTorch's on top. A list that holds nothing but bools is a mask. Every other list is int64: a float is truncated toward zero, so `x[[1.7]]` is `x[[1]]`, and an empty list is an int64 tensor with no elements.

**A mask with no axes.** A Python bool or a 0-d bool tensor covers no axis of `x`. PyTorch gives `x` a new axis of size 1 at that place and lays the mask over it as a mask of shape `(1,)`. `x[True]` therefore has the elements of `x[None]`, and `x[False]` has the same shape with size 0 on the new axis.

> [!CHECK `y` has shape `(2, 5)`. What is the shape of `y[dd.tensor([True, False])]`?]
> `(1, 5)`: one entry is true, so row 0 is selected once. Reading the mask as the integers 1 and 0 selects rows 1 and 0 and gives shape `(2, 5)`. `True` is 1 in Python, and nothing raises.

## Specification

```python
def _list_index(item, device): ...
def _expand_masks(t, index): ...
def _split_index(t, index): ...          # one line changes
```

The tests call all three, and `x[index]`.

**`_list_index(item, device)`** returns the tensor that the list or tuple `item` stands for, on `device`.

- A bool tensor when `item` holds bools and nothing else, at any depth.
- An int64 tensor otherwise. A float is truncated toward zero, a bool beside a number counts as 0 or 1, and an empty sequence gives an int64 tensor with no elements.
- Errors are those of `dd.tensor(item, dtype=dd.int64)`: `ValueError` for ragged nesting, `RuntimeError` for a nan or an infinity.

**`_expand_masks(t, index)`** takes the index as a tuple and returns `(view, items)`: a view of `t` and a tuple of items that select from `view` what `index` selects from `t`, with int64 tensors as the only index tensors.

- A list or a tuple is replaced by `_list_index` of it, on the device of `t`. When that is a mask, the next rule applies.
- A mask with $k \ge 1$ axes is replaced by $k$ items: the columns of its `nonzero()`, in order. It covers the $k$ axes of `t` that start where an integer in its place would index. Count as basic indexing does: an integer or a slice before it uses one axis, a mask its own number of axes, `None` none, and the `...` whatever the items after it leave over.
- A Python bool is a 0-d mask. A 0-d mask is replaced by one item: `view` gets a new axis of size 1 where the mask would start (`unsqueeze`), and the item is the column of the mask's `nonzero()` after `reshape(1)`.
- Every other item stays as it is, and `view` is `t` when the index has no 0-d mask.

| input | raises |
|---|---|
| a size of a mask differs from the axis it covers | `IndexError` |
| a mask covers more axes than `t` has left | `IndexError` |
| a mask on another device than `t` | `RuntimeError` |

The last row differs from PyTorch, as for an int64 index tensor in the previous lesson.

**`_split_index`** is as before, applied to what `_expand_masks` returns. An element of a list that is out of range raises `IndexError` there.

## Example

```python
x = dd.arange(12).view(3, 4)
r = dd.tensor([True, False, True])
c = dd.tensor([False, True, True, False])
x[x > 9]                 # [10, 11]
```

`(x > 9).nonzero()` is `[[2, 2], [2, 3]]`. Its columns are `[2, 2]` and `[2, 3]`, and `x[dd.tensor([2, 2]), dd.tensor([2, 3])]` is `[10, 11]`.

| expression | rewritten index | result |
|---|---|---|
| `x[r]` | `[0, 2]` | rows 0 and 2, shape `(2, 4)` |
| `x[:, c]` | `:, [1, 2]` | `[[1, 2], [5, 6], [9, 10]]` |
| `x[[1.7]]` | `[1]` | row 1, shape `(1, 4)` |
| `x[True]` | `[0]` on `x.unsqueeze(0)` | shape `(1, 3, 4)` |
| `x[False]` | `[]` on `x.unsqueeze(0)` | shape `(0, 3, 4)` |
| `x[r, 1:]` | ? | ? |
| `x[r, c]` | ? | ? |
| `x[[True, False, True], [1, 3]]` | ? | ? |

## Constraints

- Results are compared with PyTorch 2.15 exactly, on shape, dtype, and values, for sources that are strided and offset and for masks that are views.
- On a device that counts calls, each mask costs exactly one `download`. Each int64 index tensor of the rewritten index costs at most two reads, one `take` call gathers the elements, and no element of `x` is read. The tests also run on a device with opaque buffers.
- No NumPy and no PyTorch in your file.

## Why this matters

`x[x > 0]` is how real code filters: `loss[labels != ignore_index]` drops the positions that do not count, and `logits[~padding_mask]` keeps the tokens that are not padding. Each of them has a result whose size is known only after the mask has been read. A device that queues its kernels has to finish the queue and report the count to the host before the result can be allocated. `masked_fill` and `where` return a fixed shape and need no such stop, which is the reason to prefer them where either would do.
