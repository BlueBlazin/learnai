After this lesson your library can hold numbers in a typed buffer, describe a tensor as an offset, a shape, and strides over that buffer, and read any element back with `tolist()` and `item()`. This is lesson 1 of 16 and the first of the memory group (lessons 1 to 5). Every later lesson adds to the file you write here.

## What is already in your file

The starter holds about 200 lines of finished code. You do not need to read all of it now.

Read now:

- **`DType`** and the four dtypes `float32`, `float64`, `int64`, `bool`. A dtype has a `name`, a `typecode` (the `array.array` code that stores it), an `itemsize` in bytes, a `category` (0 for bool, 1 for integers, 2 for floats: a higher category wins when dtypes are mixed), and a `python_type` that converts a Python value the way a cast does: `float`, `int` (truncates toward zero), or Python's `bool` (true for anything nonzero). After the line `bool = DType(...)` the name `bool` means the dtype. Python's own `bool` is `builtins.bool`.
- **`_PYTHON_TYPE`**, the same conversion looked up by typecode. A buffer knows its typecode, so the device can cast without being told the dtype.
- **The memory half of `Device`**: `allocate`, `upload`, `download`, `read`, and `write`, with their docstrings. This is the contract you implement in `PythonDevice`.
- **`_find_device(spec)`**, which turns `None`, a registered name, or a `Device` into a `Device`. `None` means the device registered as `"python"`.
- **`_normalize_dim(dim, ndim)`**, which wraps a negative axis number and raises PyTorch's `IndexError` when it is out of range. With `ndim = 0` it accepts 0 and -1, which later lessons need.

Skip until the lesson that needs it:

- The kernels of `Device` (`fill` through `put_add`) and the `View` record they take. Lesson 4 writes the first two kernels.
- `_unpack` and `_has_tensor_index`, helpers for later lessons.
- `_format_tensor` and `Tensor.__repr__`. They print a tensor in PyTorch's layout and work as soon as your `tolist()`, `numel()`, `ndim`, and `dtype` do. `print(t)` is then your debugging tool. Floats are always printed with four decimals, so very large and very small values look different from PyTorch, which switches to scientific notation.

The starter does not import `array`. Add `import array` yourself.

## Mental model

A **storage** is one flat row of cells, all of one dtype, numbered from 0. It has no shape. A **tensor** is a small record laid over a storage:

- **offset**: the storage position of the tensor's first element,
- **shape**: the size of each axis,
- **strides**: for each axis, how many cells to move when the index on that axis grows by 1.

The element at index $(i_0, \ldots, i_{k})$ is the storage cell at position

$$
\text{offset} + \sum_{d} i_d \cdot \text{strides}[d] .
$$

This is the **address formula**. Strides are counted in elements, as in PyTorch, not in bytes. Nothing requires the strides to match the shape in any way. They may skip cells, they may be 0, and two tensors may cover the same cells of one storage with different records.

![Each cell holds its own position. The tensor covers cells 1, 3, 5, 7, 9, and 11, and its element `[1, 2]` is cell 11.](assets/address-formula.svg)

One layout is common enough to have a name. A tensor is laid out in **row-major** order when its elements sit in consecutive cells with the last index moving fastest. The strides of that layout are the **contiguous strides** of the shape: each stride is the product of the sizes to its right, and the last stride is 1. Shape `(2, 3, 4)` has contiguous strides `(12, 4, 1)`.

> [!CHECK A storage holds the numbers 0 to 11, each in the cell of the same number. A tensor over it has offset 4, shape `(2, 2)`, and strides `(6, 1)`. What does `tolist()` return?]
> `[[4, 5], [10, 11]]`. Row 0 starts at cell 4 and row 1 starts 6 cells later, at cell 10. The tempting answer `[[4, 5], [6, 7]]` reads four consecutive cells from the offset. That ignores the strides and is right only for a tensor in row-major order.

## Specification

Write the bodies of the stubs in the starter. The signatures are fixed. The attribute names below are the data layout of the course: later lessons, the reference pieces a learner may adopt, and the judge all read them.

### The python device

```python
class PythonDevice(Device):
    def allocate(self, n, dtype): ...
    def upload(self, values, dtype): ...
    def download(self, buffer): ...
    def read(self, buffer, position): ...
    def write(self, buffer, position, value): ...
```

A buffer of this device is an `array.array` with the typecode of its dtype. A typed array is the right container because it stores each value in the dtype's own width: `0.1` put into a float32 array is rounded to the nearest float32 and reads back as `0.10000000149011612`, exactly as it does in PyTorch. A Python list would keep the float64 value.

- `allocate(n, dtype)` returns a buffer of `n` zeros. `n` may be 0.
- `upload(values, dtype)` returns a buffer holding the flat list `values`, each value cast with `dtype.python_type` first. `1.7` cast to int64 is `1`, `-1.7` is `-1`, and `0.1` cast to bool is `True`.
- `download(buffer)` returns every element as a flat list of Python values. `read(buffer, position)` returns one. An element of a bool buffer comes back as a Python `bool`, of an int64 buffer as an `int`, of a float buffer as a `float`. An `array.array` of typecode `"B"` holds small integers, so the conversion back to `bool` is yours to make.
- `write(buffer, position, value)` casts `value` the way `upload` does and stores it.

### Storage

```python
class Storage:
    def __init__(self, device, dtype, size=0, values=None): ...
    def tolist(self): ...
```

A storage has five attributes: `device`, `dtype`, `size` (the number of cells), `buffer` (what the device returned), and `_version` (an integer, 0 for a new storage). `_version` counts in-place writes, starting in the next lesson. With `values`, a flat list, the storage uploads them and `size` is their count. Without, it allocates `size` zeros. `tolist()` returns every cell in storage order.

A storage never touches its buffer. It asks its device. The same rule holds for `Tensor`: only device code indexes a buffer. The judge runs your library on a device whose buffers refuse indexing, `len`, and iteration.

### Two helpers that later lessons call by name

```python
def _contiguous_strides(shape): ...
def _scalar_dtype(value): ...
```

- `_contiguous_strides(shape)` returns the contiguous strides of `shape` as a tuple. A size of 0 counts as 1 in the products, as in PyTorch: shape `(2, 0, 3)` gives `(3, 3, 1)`. The empty shape gives `()`.
- `_scalar_dtype(value)` returns the dtype PyTorch gives a Python scalar: `bool` for a Python bool, `int64` for an int, `float32` for a float. Anything else raises `TypeError`. A Python bool is also an `int` to `isinstance`, so the order of the tests matters.

Keep both names and meanings. Lessons 4, 7, and 8 use them.

### Tensor

```python
class Tensor:
    def __init__(self, storage, shape, strides=None, offset=0): ...
```

The constructor stores what it is given and checks nothing. It sets `_storage`, `shape` (a tuple), `_strides` (a tuple: `strides`, or the contiguous strides of `shape` when `strides` is `None`), `_offset`, and `_base`, which is `None` until the next lesson uses it.

| member | result |
|---|---|
| `dtype` (property) | the dtype of the storage |
| `ndim` (property), `dim()` | the number of axes |
| `_version` (property) | the storage's `_version`, read from the storage each time |
| `size(dim=None)` | `shape`, or the size of axis `dim` |
| `stride(dim=None)` | the strides as a tuple, or the stride of axis `dim` |
| `storage_offset()` | the offset |
| `numel()` | the number of elements: the product of the sizes, 1 for a 0-d tensor |
| `len(t)` | the size of axis 0; `TypeError` for a 0-d tensor |
| `item()` | the one element of a one-element tensor, as a Python value |
| `bool(t)` | the truth of that one element |
| `tolist()` | the elements as nested lists of Python values |

- In `size(dim)` and `stride(dim)` a negative `dim` counts from the end, and a `dim` outside `[-ndim, ndim - 1]` raises `IndexError`. `_normalize_dim` does both. A 0-d tensor has no axis, so on it `size(dim)` and `stride(dim)` raise `IndexError` for every `dim`, 0 and -1 included. That is PyTorch's behavior, and these two methods have to make the check themselves, because `_normalize_dim` accepts 0 and -1 there.
- `item()` and `bool(t)` accept any number of axes as long as there is exactly one element, so `(1, 1)` is fine. Any other element count, 0 included, raises `RuntimeError`.
- `tolist()` nests one level per axis and reads element $(i_0, \ldots, i_k)$ through the address formula. A 0-d tensor gives the bare value. An axis of size 0 gives an empty list at its depth.
- `item()` and `tolist()` return the Python values the device's `read` returns.

### `dd.tensor`

```python
def tensor(data, dtype=None, device=None): ...
def _flatten_nested(data): ...
```

`tensor(data)` builds a tensor from a number or from nested lists or tuples.

- The shape is the nesting: `[[1, 2, 3], [4, 5, 6]]` has shape `(2, 3)`, a bare number has shape `()`, `[]` has shape `(0,)`, and `[[], []]` has shape `(2, 0)`.
- The result owns a new storage that holds exactly the elements in row-major order, with contiguous strides and offset 0.
- Without `dtype`, the dtype comes from all the values, in any order: all bools give `bool`, bools and ints give `int64` (`[2, True]` as much as `[True, 2]`), and one float anywhere gives `float32`. No values at all give `float32`. In terms of `DType.category`, the result is the dtype of the highest category among the values.
- With `dtype`, every value is cast to it.
- `device` goes through `_find_device`.
- Ragged nesting is refused. Lists at one depth that differ in length raise `ValueError` (`[[1, 2], [3]]`). A number beside a list raises `TypeError` (`[[1, 2], 3]`).

`_flatten_nested(data)` is the helper the reference uses for the first two points: it returns the pair `(shape, flat)`. Write it, or leave its stub alone and structure `tensor` your own way. Nothing else calls it.

The library is pure Python on the standard library.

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

The four tensors share one storage. `dd.tensor` instead makes a new storage each time:

```python
t = dd.tensor([[1.5, 2, -3], [4, 5, 6]])
t.shape, t.stride(), t.storage_offset()  # (2, 3), (3, 1), 0
t.dtype                                  # dyad.float32
t._storage.tolist()                      # [1.5, 2.0, -3.0, 4.0, 5.0, 6.0]
dd.tensor([0.1]).item()                  # 0.10000000149011612
```

## Constraints

- Results are compared with PyTorch 2.15 exactly: shape, dtype, strides, offset, and every value with its Python type.
- Tests build tensors directly with `Tensor(storage, shape, strides, offset)`. Strides may be 0 or larger than any contiguous stride, and the storage may be longer than the tensor needs.
- Tensors have at most 4 axes and a few hundred elements.
- The values given to `dd.tensor` are Python bools, ints inside the int64 range, and floats. The docstrings of `tensor` and `_flatten_nested` say what the reference does with an int outside that range and with a string; neither is tested.
- No NumPy and no PyTorch in your file.

## Why this matters

PyTorch stores a tensor the same way. A `torch.Tensor` points at a storage and keeps an offset, sizes, and strides, all counted in elements. `x.stride()`, `x.storage_offset()`, and `x.untyped_storage()` show them. Transposing, slicing, and broadcasting a tensor in PyTorch change only that record, which is why they cost the same for ten elements and for ten billion, and why a write through one tensor can show up in another.

Code that reads a tensor as if it were always in row-major order works on freshly made tensors and returns wrong numbers on the first transposed or sliced one. The rest of this module depends on every read going through the address formula.
