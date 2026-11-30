## The idea

A storage is a row of cells and has no shape. A tensor is three small pieces of bookkeeping over it, and one invariant ties them together:

$$
\text{element } (i_0, \ldots, i_k) \text{ is the cell at } \text{offset} + \sum_d i_d \cdot \text{strides}[d] .
$$

Every read in the library goes through this formula. Nothing else gives a tensor its values, so nothing else has to stay consistent: a tensor whose strides have no relation to its shape is as valid as one in row-major order.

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

The tensor calls `device.read` and never writes `buffer[position]`. On the python device the two do the same thing. The difference is who is allowed to know what a buffer is, and the lesson on devices depends on the answer being "only the device".

```python
def _contiguous_strides(shape):
    strides = [1] * len(shape)
    for d in range(len(shape) - 2, -1, -1):
        strides[d] = strides[d + 1] * max(shape[d + 1], 1)
    return tuple(strides)
```

The strides are built from the right, each from its neighbor. `max(size, 1)` is PyTorch's convention for an empty axis: without it, every stride to the left of a size of 0 would be 0. The constructor uses this function for its default and for nothing else: a tensor built with explicit strides keeps them, whatever they are.

`size(dim)` and `stride(dim)` check the range of `dim` themselves and then index the tuple, which counts a negative `dim` from the end. A plain `self.shape[dim]` raises `IndexError` for the same inputs, with Python's message in place of PyTorch's. On a 0-d tensor every `dim` is out of range. That is worth knowing because most PyTorch methods treat a 0-d tensor as if it had one axis and accept 0 and -1; these two do not.

## Common mistakes

- **Reading consecutive cells from the offset** (`strides_ignored`). Using the contiguous strides of the shape in place of the tensor's own gives the right answer for every tensor in row-major order and the wrong one for shape `(3, 2)` with strides `(1, 3)`: it returns `[[0, 1], [2, 3], [4, 5]]` where the tensor is `[[0, 3], [1, 4], [2, 5]]`.
- **Starting at cell 0** (`offset_ignored`, `item_reads_first_cell`). The offset is part of every address. A fresh tensor has offset 0, so the bug stays hidden until the first slice.
- **Treating the tensor as its storage** (`tolist_assumes_contiguous`). Downloading the buffer and cutting it into the shape ignores both offset and strides, and it also assumes the storage has exactly `numel()` cells. A tensor may cover 4 cells of a storage of 12.
- **A size of 0 multiplied in** (`zero_size_stride_zero`). Shape `(2, 0, 3)` then gets strides `(0, 3, 1)` where PyTorch reports `(3, 3, 1)`. No element is ever read through them, and the record still has to match.
- **A tensor with numbers of its own** (`tensor_copies_cells`). Downloading the cells in the constructor and reading the copy gives every right answer until a cell of the storage changes. From the lesson that writes on, a tensor made before a write would keep showing the old value.
- **Reaching for NumPy** (`uses_numpy`). The library is the thing NumPy would otherwise be.

## Complexity

`tolist()` makes one device read per element and one list per index prefix, so $O(n)$ time and memory for $n$ elements. All accessors are $O(1)$ except `numel()` and `_contiguous_strides`, which are linear in the number of axes.

## In the wild

PyTorch's `Tensor.tolist()` is `tensor_to_list` in `torch/csrc/utils/tensor_list.cpp`, and the work is done by `recursive_to_list(data, sizes, strides, dim, scalarType, elementSize)`. Put it beside your `tolist`:

- **The same.** It recurses one axis at a time. When `dim == ndim` it loads one scalar from `data`. Otherwise it builds a list of `sizes[dim]` children and moves `data` forward by the stride of that axis after each one. The offset never appears inside the recursion, because the starting pointer already includes it.
- **Different.** `data` is a `const char*`, a pointer to bytes, so each step is `strides[dim] * elementSize`. The tensor's record still counts in elements: the comment on `TensorImpl::storage_offset()` in `c10/core/TensorImpl.h` warns that it is "NOT computed in bytes", and `TensorImpl::data_impl` multiplies it by the item size once, when it turns the storage pointer into the pointer to the first element.

Counting the record in elements and converting to bytes at the last moment keeps the dtype out of all view arithmetic. Every later lesson of this module edits offsets and strides without asking how wide an element is.

One more difference matters later. Before it reads, `tensor_to_list` moves a tensor that is not on the CPU to the CPU in one transfer. Your `tolist` asks the device for one element at a time, which is free on the python device and would be one readback per element on a GPU. The lesson on devices comes back to this.
