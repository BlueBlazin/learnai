## The idea

A storage is a row of cells and has no shape. A tensor is three small pieces of bookkeeping over it, and one invariant ties them together:

$$
\text{element } (i_0, \ldots, i_k) \text{ is the cell at } \text{offset} + \sum_d i_d \cdot \text{strides}[d] .
$$

Every read in the library goes through this formula. Nothing else gives a tensor its values, so nothing else has to stay consistent: a tensor whose strides have no relation to its shape is as valid as one that `dd.tensor` made.

The formula is a sum of one term per axis, so it can be built one axis at a time. Fixing the first index at `i` leaves a tensor with one axis fewer whose first element is `i * strides[0]` cells further on. That is the whole of `tolist()`.

## Reference solution (Python)

```python
def tolist(self):
    read, buffer = self._storage.device.read, self._storage.buffer

    def walk(d, position):
        if d == self.ndim:
            return read(buffer, position)
        stride = self._strides[d]
        return [walk(d + 1, position + i * stride) for i in range(self.shape[d])]

    return walk(0, self._offset)
```

`walk(d, position)` is called with `position` equal to the offset plus the terms of the axes before `d`. At depth `ndim` every term has been added and `position` is the address. A 0-d tensor reaches that case at once and returns a bare value. An axis of size 0 makes an empty list and never reads. `item()` is the same read with every index 0: `read(buffer, self._offset)`.

The tensor calls `device.read` and never writes `buffer[position]`. On the python device the two do the same thing. The difference is who is allowed to know what a buffer is, and lesson 15 depends on the answer being "only the device".

The device is five short functions over `array.array`:

```python
def allocate(self, n, dtype):
    return array.array(dtype.typecode, bytes(n * dtype.itemsize))

def upload(self, values, dtype):
    return array.array(dtype.typecode, map(dtype.python_type, values))

def read(self, buffer, position):
    return _PYTHON_TYPE[buffer.typecode](buffer[position])
```

The cast happens twice on the way in, and both halves are needed. `dtype.python_type` changes the kind of the value (`int(1.7)` is `1`, `builtins.bool(0.1)` is `True`), which the array would refuse or get wrong by itself. The typed array then changes the width: a float32 array rounds `0.1` to `0.10000000149011612`. On the way out, `_PYTHON_TYPE` turns the `0` and `1` of a `"B"` array back into `False` and `True`.

`dd.tensor` needs the shape of the nesting and the values in row-major order, and one recursion gives both:

```python
def _flatten_nested(data):
    if not isinstance(data, (list, tuple)):
        return (), [data]
    inner, flat = None, []
    for position, child in enumerate(data):
        if position == 0 and isinstance(child, str):
            raise ValueError("too many dimensions 'str'")
        shape, values = _flatten_nested(child)
        if inner is None:
            inner = shape
        elif len(shape) != len(inner):
            raise TypeError("ragged nesting: an element is a number where a list is expected")
        elif shape != inner:
            raise ValueError(f"ragged nesting: element {position} has shape {shape}, ...")
        flat.extend(values)
    return (len(data), *(inner or ())), flat
```

Every child must report the shape of the first one. The check for a string only copies PyTorch's error type: PyTorch reads a string as one more level of nesting and gives up with `ValueError`. `tensor` has one more check of that kind: an int outside the int64 range raises `ValueError` when the dtype is int64, where `array.array` alone would raise `OverflowError`. No case tests either. The values come out in row-major order because a depth-first walk finishes each innermost list before it starts the next. The new tensor then gets the contiguous strides of its shape, which is the one layout where the address formula visits the cells in the order they were stored.

## Common mistakes

- **Reading consecutive cells from the offset** (`strides_ignored`). Using the contiguous strides of the shape in place of the tensor's own gives the right answer for every tensor `dd.tensor` makes and the wrong one for shape `(3, 2)` with strides `(1, 3)`: it returns `[[0, 1], [2, 3], [4, 5]]` where the tensor is `[[0, 3], [1, 4], [2, 5]]`.
- **Starting at cell 0** (`offset_ignored`, `item_reads_first_cell`). The offset is part of every address. A fresh tensor has offset 0, so the bug stays hidden until the first slice.
- **Treating the tensor as its storage** (`tolist_assumes_contiguous`). Downloading the buffer and cutting it into the shape ignores both offset and strides, and it also assumes the storage has exactly `numel()` cells. A tensor may cover 4 cells of a storage of 12.
- **Strides in bytes** (`byte_strides`). Multiplying by the item size gives `(12, 4)` for a float32 tensor of shape `(2, 3)`. PyTorch and `dyad` count in elements, so the same shape has the same strides in every dtype.
- **`float64` for a Python float** (`float_default_float64`). A Python float is a float64, but PyTorch's default float dtype is float32, and `dd.tensor([0.1]).item()` is `0.10000000149011612`.
- **Bools read back as integers** (`bool_read_as_int`). The `"B"` array holds 0 and 1. Without the conversion in `read` and `download`, `tolist()` of a bool tensor returns `[1, 0]`.
- **The dtype from one value** (`dtype_from_last_value`). The dtype depends on all the values and not on their order: `[2, True]` and `[True, 2]` are both int64. Taking the highest `category` over every value gives that.
- **`_version` kept on the tensor** (`version_not_from_storage`). The counter belongs to the storage, and a tensor only reports it. A copy of the number on each tensor is right until the first write through another tensor.
- **Shape from the first element only** (`ragged_accepted`). Taking the length of the first child at each depth and never comparing the others accepts `[[1, 2], [3]]` as shape `(2, 2)` with three values behind it.
- **Reaching for NumPy** (`uses_numpy`). The library is the thing NumPy would otherwise be.

## Complexity

`tolist()` makes one device read per element and one list per index prefix, so $O(n)$ time and memory for $n$ elements. `dd.tensor` visits every value once. All accessors are $O(1)$ except `numel()`, which multiplies `ndim` sizes.

## In the wild

PyTorch's `Tensor.tolist()` is `tensor_to_list` in `torch/csrc/utils/tensor_list.cpp`, and the work is done by `recursive_to_list(data, sizes, strides, dim, scalarType, elementSize)`. Put it beside your `tolist`:

- **The same.** It recurses one axis at a time. When `dim == ndim` it loads one scalar from `data`. Otherwise it builds a list of `sizes[dim]` children and moves `data` forward by the stride of that axis after each one. The offset never appears inside the recursion, because the starting pointer already includes it.
- **Different.** `data` is a `const char*`, a pointer to bytes, so each step is `strides[dim] * elementSize`. The tensor's record still counts in elements: the comment on `TensorImpl::storage_offset()` in `c10/core/TensorImpl.h` warns that it is "NOT computed in bytes", and `TensorImpl::data_impl` multiplies it by the item size once, when it turns the storage pointer into the pointer to the first element.

Counting the record in elements and converting to bytes at the last moment keeps the dtype out of all view arithmetic. Every later lesson of this module edits offsets and strides without asking how wide an element is.

One more difference matters later. Before it reads, `tensor_to_list` moves a tensor that is not on the CPU to the CPU in one transfer. Your `tolist` asks the device for one element at a time, which is free on the python device and would be one readback per element on a GPU. Lesson 15 comes back to this.

`torch.tensor` shows the ragged check from the other side. In `torch/csrc/utils/tensor_new.cpp`, `compute_sizes` takes the shape from the first element at each depth and nothing else. The mismatch is caught later by `recursive_store`, which checks the length of every sequence while it writes and raises "expected sequence of length ...". The `ragged_accepted` mistake is `compute_sizes` without that second check.
