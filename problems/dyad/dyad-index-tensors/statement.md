After this lesson `x[index]` takes int64 tensors as indices, which name elements one by one, alone or mixed with integers and slices. It is the first indexing result that is never a view. Masks and lists as indices are the next lesson. This lesson is in the computing group.

## What is already in your file

- `__getitem__` with integers, slices, `None`, and `...`. The given `_has_tensor_index` sends an index here when it holds a tensor other than a 0-d int64 tensor, a list, a tuple, or a Python bool.
- For int64 tensors: `*`, `+`, `arange`, `view`, `dd.where`, the comparisons, `amin`, `amax`, and `dd.broadcast_shapes`.
- `dd.tensor`, `zeros`, `item`, and `_common_device`.
- The docstring of `take(dst, src_buffer, positions)` in `Device`, and `strided_positions`.
- New and complete in the starter: `_is_mask_or_list(item)`, true for a bool mask, a Python bool, a list, and a tuple.

Search the file for the comment line `# ---- dyad-index-tensors ----`: the stubs sit under it in three places. One more line is yours: in `__getitem__`, replace `raise NotImplementedError  # dyad-index-tensors` with `return self._getitem_tensors(index)`.

## Mental model

**Why a copy.** `x[dd.tensor([0, 2, 2])]` selects cells 0, 2, 2 of a 1-D `x`. No offset and stride visit those cells in that order, so no record over the storage of `x` is this result. It gets a storage of its own, and one kernel, `take`, fills it from the cells of `x`'s storage at given positions. The front end computes those positions, as an int64 tensor with the shape of the result.

**Positions are tensor arithmetic.** The address formula is a sum of one term per axis, and each term can be a tensor:

- an axis indexed by a tensor adds `index * stride`;
- an axis taken whole adds `arange(size) * stride`, viewed so that it lies along that axis of the result.

Add the offset and all the terms with broadcasting, and every position comes out at once.

**The basic part goes first.** Integers, slices, `None`, and `...` are applied as an ordinary view, with `:` standing in for each index tensor. That leaves a view, the *source*, in which every axis is either indexed by a tensor or taken whole, and the positions use its offset and strides.

**Where the index axes land.** The index tensors broadcast against each other to one shape $B$. In the result:

- when the indexed axes of the source are adjacent, $B$ stands in their place;
- when an axis taken whole lies between two of them, $B$ comes first, and the axes taken whole follow in order.

Adjacency is judged on the source. An integer removed its axis there, so it does not separate two index tensors. A slice does, and so does `None`, whose new axis lies between them. A `...` does when it covers at least one axis, and not when it covers none.

![With `i` and `k` of shape `(6,)`: adjacent index tensors leave their axes in place, and a slice between them sends the index axes to the front.](assets/index-axes.svg)

> [!CHECK `y` has shape `(2, 3, 4, 5)` and `k` has shape `(6,)`. What is the shape of `y[0, :, k]`?]
> `(3, 6, 5)`. The integer is applied first and leaves a source of shape `(3, 4, 5)` with one index tensor, on its axis 1, so $B$ stays in place. Counting the integer as an index tensor that the slice separates from `k` gives `(6, 3, 5)`, which PyTorch does not return.

## Specification

```python
class PythonDevice(Device):
    def take(self, dst, src_buffer, positions): ...

def _checked_index(index, size, dim, error, wrap=False): ...
def _axis_positions(size, stride, axis, ndim, device): ...
def _split_index(t, index): ...
def _index_positions(source, indices): ...

class Tensor:
    def _getitem_tensors(self, index): ...
```

The four functions are called by name in the next two lessons. Keep their names, arguments, and results.

**The kernel `take(dst, src_buffer, positions)`** sets element `i` of `dst` to `src_buffer[p]`, where `p` is element `i` of `positions`. `dst` and `positions` are views of one shape, each walked by its own offset and strides. `src_buffer` is a whole buffer and `p` a position in it, used as it is. Only the cells that `dst` covers change, and the kernel returns `None`.

**`_checked_index(index, size, dim, error, wrap=False)`** returns an int64 tensor with the shape of `index` and every element in `[0, size)`. With `wrap=True` an element `i` in `[-size, 0)` becomes `i + size`. With `wrap=False` a negative element is out of range. It raises `error(message)`, with the exception class it was given, when the dtype of `index` is not int64 and when an element is out of range. `dim` is for the message. It reads at most two elements on the host.

**`_axis_positions(size, stride, axis, ndim, device)`** returns `arange(size) * stride` as an int64 tensor on `device` with `ndim` axes: `size` at `axis` and 1 everywhere else.

**`_split_index(t, index)`** takes the index as a tuple and returns `(source, indices)`.

- An index in which `_is_mask_or_list` finds an item belongs to the next lesson. Test for it first and raise `NotImplementedError`, in one line and with no message. The lesson Masks and Lists as Indices replaces that line.
- A 0-d int64 tensor is an integer.
- `source` is the view `t[basic]`, where `basic` is the index with `:` in place of each index tensor.
- `indices` is a list with one entry per axis of `source`: `None` for an axis taken whole, or the index tensor of that axis, checked and wrapped by `_checked_index` with `IndexError` and `wrap=True`.
- An index tensor on another device than `t` raises `RuntimeError`. PyTorch differs: it moves an index tensor from the CPU to the device of `t`, which `dyad` cannot do before the lesson Devices.

**`_index_positions(source, indices)`** returns the positions, shaped like the result by the rule above. At least one entry of `indices` is a tensor.

**`_getitem_tensors(index)`** returns the selected elements as a new contiguous tensor that owns its storage, with the dtype and device of `self`. It is never a view, also when one element or every element is selected.

All of these raise `IndexError`:

| input | |
|---|---|
| an index tensor that is neither int64 nor bool | `x[dd.tensor([0.0])]` |
| an element outside `[-size, size)` | `x[:, dd.tensor([4])]` for an axis of size 4 |
| index tensors that do not broadcast | shapes `(2,)` and `(3,)` |
| more items than axes | as in basic indexing |

## Example

```python
x = dd.arange(12).view(3, 4)       # the element at (r, c) is 4 * r + c
x[dd.tensor([0, 2]), dd.tensor([1, 3])]         # [1, 11]
```

Both axes are indexed and the source is `x`: offset 0, strides `(4, 1)`. The positions are `0 + [0, 2] * 4 + [1, 3] * 1 = [1, 11]`.

```python
x[:, dd.tensor([3, 0])]            # [[3, 0], [7, 4], [11, 8]]
```

Axis 0 is taken whole and adds `arange(3) * 4`, viewed as shape `(3, 1)`: `[[0], [4], [8]]`. Axis 1 adds `[3, 0] * 1`. Their broadcast sum is `[[3, 0], [7, 4], [11, 8]]`.

| expression | result |
|---|---|
| `x.mT[dd.tensor([0, 2]), dd.tensor([1, 2])]` | positions `[0, 2] * 1 + [1, 2] * 4`: `[4, 10]` |
| `x[1, dd.tensor([0, 0, 3])]` | the source `x[1]` has offset 4: `[4, 4, 7]` |
| `x[dd.tensor([-1])]` | `[[8, 9, 10, 11]]`, shape `(1, 4)` |
| `x[dd.tensor(1), dd.tensor([0, 0, 3])]` | ? |
| `x[dd.tensor([[0], [2]]), dd.tensor([1, 3])]` | ? |

With `y` of shape `(2, 3, 4, 5)`, and `i`, `j`, and `k` of shape `(6,)`:

| expression | source axes | shape |
|---|---|---|
| `y[:, i, k]` | whole, `i`, `k`, whole | `(2, 6, 5)` |
| `y[:, i, :, k]` | whole, `i`, whole, `k` | `(6, 2, 4)` |
| `y[:, i, 0, k]` | whole, `i`, `k` | `(2, 6)` |
| `y[:, i, ..., k]` | whole, `i`, whole, `k` | `(6, 2, 4)` |
| `y[:, i, ..., j, k]` | whole, `i`, `j`, `k` | `(2, 6)` |
| `y[:, i, None, k]` | ? | ? |

## Constraints

- Results are compared with PyTorch 2.15 exactly, on shape, dtype, and values, for sources of every dtype that are strided, expanded, and offset. The four functions and the kernel are also called directly.
- An index item is an integer, a slice, `None`, `...` (once), or an int64 tensor.
- On a device that counts calls, one `take` call gathers the elements. The host reads at most two elements per index tensor, downloads nothing, and reads no element of `x`. The tests also run on a device with opaque buffers.
- No NumPy and no PyTorch in your file.

## Why this matters

An embedding layer is this operation: `weight[tokens]` gathers one row per token id, and a row is repeated as often as its token is.

PyTorch computes the same sum: its kernel adds `index * stride` per indexed axis to find each source element.
