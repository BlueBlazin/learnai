## The idea

A view is an offset and one stride per axis, so it can only select cells that are evenly spaced along each axis. An index tensor selects any cells, in any order, with repeats. The result therefore has its own storage, and something has to say which cell of the source goes into each cell of the result. That something is a tensor of storage positions with the shape of the result, and the kernel `take` is one loop over it.

The positions come from the address formula, read as tensor arithmetic. `offset + sum(i_d * strides[d])` has one term per axis. For an indexed axis the term is the index tensor times the stride. For an axis taken whole it is `arange(size)` times the stride. Shape each term so that it varies along the right result axes, add them with broadcasting, and the sum is every position at once. The front end never loops over elements.

The invariant: the element of `positions` at a result index is the storage position of the source element that the result has at that index. Because the positions are absolute positions in the storage, the kernel needs the whole buffer and no record of the source.

## Reference solution (Python)

```python
def take(self, dst, src_buffer, positions):
    out, index = dst.buffer, positions.buffer
    for po, pp in zip(strided_positions(dst), strided_positions(positions)):
        out[po] = src_buffer[index[pp]]

def _checked_index(index, size, dim, error, wrap=False):
    if index.dtype is not int64:
        raise error(...)
    if index.numel() == 0:
        return index
    low, high = index.amin().item(), index.amax().item()
    lowest = -size if wrap else 0
    if low < lowest or high >= size:
        raise error(...)
    return where(index < 0, index + size, index) if low < 0 else index

def _axis_positions(size, stride, axis, ndim, device):
    shape = [1] * ndim
    shape[axis] = size
    return (arange(size, device=device) * stride).view(shape)
```

The bounds check costs two reductions and two reads, whatever the size of the index tensor.

```python
def _split_index(t, index):
    device = t._storage.device
    basic, pending = [], []
    for item in index:
        if isinstance(item, (list, tuple)):
            item = tensor(item, dtype=None if item else int64, device=device)
        elif isinstance(item, Tensor) and item.ndim == 0 and item.dtype is int64:
            item = item.item()
        if not isinstance(item, Tensor):
            basic.append(item)
            pending.append(None)
        elif item.dtype is bool:
            found = item.nonzero()
            for k in range(item.ndim):
                basic.append(slice(None))
                pending.append((found[:, k], item.shape[k]))
        elif item.dtype is int64:
            basic.append(slice(None))
            pending.append((item, None))
        else:
            raise IndexError(...)
    source = t[tuple(basic)]
    specified = sum(1 for item in basic if item is not None and item is not Ellipsis)
    indices = [None] * source.ndim
    axis, expanded = 0, False
    for item, entry in zip(basic, pending):
        if item is Ellipsis:
            axis += 0 if expanded else t.ndim - specified
            expanded = True
        elif item is None or isinstance(item, slice):
            if entry is not None:
                ix, mask_size = entry
                size = source.shape[axis]
                if mask_size is None:
                    ix = _checked_index(ix, size, axis, IndexError, wrap=True)
                elif mask_size != size:
                    raise IndexError(...)
                indices[axis] = ix
            axis += 1
    return source, indices
```

The first loop builds a basic index with a `:` for each index tensor and keeps the tensors beside it. `t[tuple(basic)]` is then the basic indexing of the earlier lessons, with all its errors. The second loop walks the same items and counts axes of the view, so that each tensor is filed under the axis its `:` became. An integer is skipped there, because it left no axis. (The reference also refuses a 0-d mask and an index tensor on another device.)

```python
def _index_positions(source, indices):
    device = source._storage.device
    indexed = [d for d, ix in enumerate(indices) if ix is not None]
    try:
        index_shape = broadcast_shapes(*[indices[d].shape for d in indexed])
    except RuntimeError:
        raise IndexError(...) from None
    adjacent = indexed[-1] - indexed[0] + 1 == len(indexed)
    lead = indexed[0] if adjacent else 0
    whole = [d for d in range(source.ndim) if indices[d] is None]
    before, after = whole[:lead], whole[lead:]
    ndim = len(whole) + len(index_shape)
    positions = tensor(source._offset, dtype=int64, device=device)
    for d in indexed:
        term = indices[d] * source._strides[d]
        positions = positions + term.view(term.shape + (1,) * len(after))
    for axis, d in enumerate(before):
        positions = positions + _axis_positions(source.shape[d], source._strides[d], axis, ndim, device)
    for axis, d in enumerate(after, start=lead + len(index_shape)):
        positions = positions + _axis_positions(source.shape[d], source._strides[d], axis, ndim, device)
    return positions
```

`lead` is the result axis where the block of index axes starts. When the indexed axes are adjacent, the axes taken whole before them are exactly `whole[:lead]`. When they are not, `lead` is 0 and every axis taken whole comes after the block. An index term gets `len(after)` trailing axes of size 1, and broadcasting aligns everything from the right.

```python
def _getitem_tensors(self, index):
    device = self._storage.device
    source, indices = _split_index(self, index)
    positions = _index_positions(source, indices)
    out = zeros(positions.shape, dtype=self.dtype, device=device)
    device.take(out._operand(), self._storage.buffer, positions._operand())
    return out
```

## Common mistakes

- **A kernel that assumes row-major operands** (`take_ignores_dst_strides`, `take_ignores_position_strides`). The front end passes contiguous records today. The next lessons and other devices rely on the contract.
- **Wrapping when not asked** (`checked_index_always_wraps`), and **negatives left in** (`checked_index_keeps_negatives`). A position computed from $-1$ lies one stride before the view. Python then reads a neighboring cell, or a cell from the end of the buffer, and nothing raises.
- **No bounds check** (`out_of_range_not_refused`). An index one past the end of a row is the first cell of the next row.
- **An axis term on the wrong axis** (`axis_positions_on_axis_zero`).
- **The block always in place** (`separated_axes_stay_in_place`), or **always first** (`adjacent_axes_go_first`).
- **Adjacency read off the written index** (`an_integer_separates`, `none_does_not_separate`). `y[:, i, 0, k]` has an item between `i` and `k`, and they are adjacent. `y[:, i, None, k]` has one too, and they are not. Only the axes of the source decide.
- **Positions of a contiguous tensor** (`positions_ignore_the_view`). Right until the source is a row, a transpose, or a stepped slice.
- **Index tensors of one shape only** (`index_tensors_must_have_one_shape`). A column and a row select a grid.
- **A mask read as integers** (`mask_read_as_integers`). `x[mask]` then returns elements 0 and 1, repeated.
- **A mask of the wrong size accepted** (`mask_shape_not_checked`), and **a float index accepted** (`float_index_accepted`).
- **A view for one index** (`one_index_returns_a_view`). `x[dd.tensor([1])]` and `x[1:2]` have the same elements. The first owns its storage.
- **Gathering on the host** (`gathers_on_the_host`). One device read per element.

## Complexity

One `take` call over the result's elements, and a positions tensor of that size. Building it costs one `binary` kernel call or two per axis of the source. Each int64 index tensor costs two reductions and two reads, and each mask one `nonzero`, which is a download of the mask.

## In the wild

Put `_split_index` and `_index_positions` beside three places in PyTorch.

- **The basic part first.** `handleDimInMultiDimIndexing` in `aten/src/ATen/TensorIndexing.h` walks the items once. An integer is applied on the spot with `applySelect`, a slice with `applySlice`, and `None` with `unsqueeze`. A tensor is only recorded, by `recordTensorIndex`, at the axis it belongs to. A 0-d integer tensor goes to `applySelect` like an integer. That is why an integer does not separate two index tensors.
- **Adjacent or not.** `hasContiguousSubspace` in `aten/src/ATen/native/IndexingUtils.h` looks for an undefined entry between the first and the last index tensor. When there is one, `transposeToFront` permutes the indexed axes to the front. `expandTensors`, in the same file, replaces a mask by the columns of its `nonzero`.
- **Positions, computed in the kernel.** The comment at the top of `aten/src/ATen/native/TensorAdvancedIndexing.cpp` describes the plan: broadcast the index tensors, record the stride of each indexed axis, and give the indexed axes of the source a stride of 0 (`restride_src`). PyTorch never stores a positions tensor. `Indexer::get` in `aten/src/ATen/native/cpu/IndexKernelUtils.h` reads one value from each index tensor per element and adds `value * original_strides[j]` to an offset. The bounds check and the wrap of a negative index are in that loop too, where yours are two reductions before it.
