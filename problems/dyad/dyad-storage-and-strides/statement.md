After this lesson your library can describe a tensor as an offset, a shape, and strides over a storage, and read any element back with `tolist()` and `item()`. This lesson is in the memory group. Every later lesson reads elements the way you read them here.

## What is already in your file

From the previous lesson, this one uses:

- `Storage`, with its `device`, `buffer`, and `dtype`;
- `device.read(buffer, position)`, which returns one cell as a Python value.

The starter adds three finished members of `Tensor`, under your stubs: `dim()`, `len(t)`, and `__repr__`.

`__repr__` calls `_format_tensor`, which you can leave unread. It prints a tensor in PyTorch's layout and works as soon as your `tolist()`, `numel()`, `ndim`, and `dtype` do, so `print(t)` is then your debugging tool. It never uses scientific notation. PyTorch does for some tensors (`torch.tensor([0.1, 100.25])` prints as `tensor([1.0000e-01, 1.0025e+02])`), and those print differently in your library.

Search the file for the comment line `# ---- dyad-storage-and-strides ----`: the stubs sit under it in two places.

## Mental model

A storage is one flat row of cells with no shape. A **tensor** is a small record laid over a storage:

- **offset**: the storage position of the tensor's first element,
- **shape**: the size of each axis,
- **strides**: for each axis, how many cells to move when the index on that axis grows by 1.

The element at index $(i_0, \ldots, i_{k})$ is the storage cell at position

$$
\text{offset} + \sum_{d} i_d \cdot \text{strides}[d] .
$$

This is the **address formula**. Strides are counted in elements, as in PyTorch, not in bytes. Nothing requires the strides to match the shape in any way. They may skip cells, they may be 0, and two tensors may cover the same cells of one storage with different records.

![Each cell holds its own position. The tensor covers cells 1, 3, 5, 7, 9, and 11, and its element `[1, 2]` is cell 11.](assets/address-formula.svg)

![Explore the address formula on five strided views over flat storage. Pick a preset or click any cell to trace offset, row stride, and column stride.](interactive:strided-address)

One layout is common enough to have a name. A tensor is laid out in **row-major** order when its elements sit in consecutive cells with the last index moving fastest. The strides of that layout are the **contiguous strides** of the shape: each stride is the product of the sizes to its right, and the last stride is 1. Shape `(2, 3, 4)` has contiguous strides `(12, 4, 1)`.

> [!CHECK A storage holds the numbers 0 to 11, each in the cell of the same number. A tensor over it has offset 4, shape `(2, 2)`, and strides `(6, 1)`. What does `tolist()` return?]
> `[[4, 5], [10, 11]]`. Row 0 starts at cell 4 and row 1 starts 6 cells later, at cell 10. The tempting answer `[[4, 5], [6, 7]]` reads four consecutive cells from the offset. That ignores the strides and is right only for a tensor in row-major order.

## Specification

Write the bodies of the stubs in the starter. The signatures are fixed. The attribute names below are the data layout of the course: later lessons, the reference pieces a learner may adopt, and the judge all read them.

### `_contiguous_strides(shape)`

Returns the contiguous strides of `shape` as a tuple. A size of 0 counts as 1 in the products, as in PyTorch: shape `(2, 0, 3)` gives `(3, 3, 1)`. The empty shape gives `()`. A later lesson calls this helper by name, so keep its name and meaning.

### Tensor

```python
class Tensor:
    def __init__(self, storage, shape, strides=None, offset=0): ...
```

The constructor stores what it is given, checks nothing, and copies nothing. It sets `_storage`, `shape` (a tuple), `_strides` (a tuple: `strides`, or the contiguous strides of `shape` when `strides` is `None`), `_offset`, and `_base`, which is `None` until the lesson on views uses it. A tensor holds no elements of its own: `item()` and `tolist()` read the storage each time they are called, so a cell that changes after the tensor was made is read with its new value.

| member | result |
|---|---|
| `dtype` (property) | the dtype of the storage |
| `ndim` (property) | the number of axes |
| `size(dim=None)` | `shape`, or the size of axis `dim` |
| `stride(dim=None)` | the strides as a tuple, or the stride of axis `dim` |
| `storage_offset()` | the offset |
| `numel()` | the number of elements: the product of the sizes, 1 for a 0-d tensor |
| `item()` | the one element of a one-element tensor, as a Python value |
| `bool(t)` | the truth of that one element |
| `tolist()` | the elements as nested lists of Python values |

- In `size(dim)` and `stride(dim)` a negative `dim` counts from the end, and a `dim` outside `[-ndim, ndim - 1]` raises `IndexError`. A 0-d tensor has no axis, so on it every `dim` raises `IndexError`, 0 and -1 included.
- `item()` and `bool(t)` accept any number of axes as long as there is exactly one element, so `(1, 1)` is fine. Any other element count, 0 included, raises `RuntimeError`.
- `tolist()` nests one level per axis and reads element $(i_0, \ldots, i_k)$ through the address formula. A 0-d tensor gives the bare value. An axis of size 0 gives an empty list at its depth.
- `item()` and `tolist()` return the Python values the device's `read` returns. A tensor never indexes a buffer: the judge also runs these methods on a device whose buffers refuse it.

## Example

One storage of 12 float32 cells holds the numbers `0.0` to `11.0`, each in the cell of the same number, so an output shows which cells were read.

```python
import dyad as dd

storage = dd.Storage(dd._find_device("python"), dd.float32, values=[float(p) for p in range(12)])

dd.Tensor(storage, (2, 3)).tolist()             # [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
dd.Tensor(storage, (3, 2), (1, 3), 0).tolist()  # [[0.0, 3.0], [1.0, 4.0], [2.0, 5.0]]
dd.Tensor(storage, (2, 3), (6, 2), 1).tolist()  # [[1.0, 3.0, 5.0], [7.0, 9.0, 11.0]]
dd.Tensor(storage, (2, 2), (6, 1), 4).tolist()  # [[4.0, 5.0], [10.0, 11.0]]
```

The third tensor is the one in Figure 1. Its record is offset 1, shape `(2, 3)`, strides `(6, 2)`.

1. **The first element.** Index `(0, 0)` is at $1 + 0 \cdot 6 + 0 \cdot 2 = 1$, the offset itself.
2. **A step along the last axis.** Index `(0, 1)` is at $1 + 0 \cdot 6 + 1 \cdot 2 = 3$, and `(0, 2)` is at 5. Row 0 is cells 1, 3, 5.
3. **A step along the first axis.** Index `(1, 0)` is at $1 + 1 \cdot 6 + 0 \cdot 2 = 7$. Row 1 starts 6 cells after row 0 and is cells 7, 9, 11.
4. **Any element directly.** Index `(1, 2)` is at $1 + 1 \cdot 6 + 2 \cdot 2 = 11$.

The first two tensors cover the same six cells, 0 to 5. The first has the contiguous strides of its shape. The second walks the same cells in a different order, and no number in the storage moved to make that happen.

## Constraints

- Results are compared with PyTorch 2.15 exactly: shape, dtype, strides, offset, and every value with its Python type.
- Tests build tensors directly with `Tensor(storage, shape, strides, offset)`. Strides may be 0 or larger than any contiguous stride, and the storage may be longer than the tensor needs.
- Tensors have at most 4 axes and a few hundred elements.
- No NumPy and no PyTorch in your file.

## Why this matters

PyTorch stores a tensor the same way. A `torch.Tensor` points at a storage and keeps an offset, sizes, and strides, all counted in elements. `x.stride()`, `x.storage_offset()`, and `x.untyped_storage()` show them. Transposing, slicing, and broadcasting a tensor in PyTorch change only that record, which is why they cost the same for ten elements and for ten billion, and why a write through one tensor can show up in another.

Code that reads a tensor as if it were always in row-major order works on freshly made tensors and returns wrong numbers on the first transposed or sliced one. The rest of this module depends on every read going through the address formula.
