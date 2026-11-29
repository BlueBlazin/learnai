## The idea

A tensor finds an element with `offset + sum(index[d] * strides[d])`. An axis with stride 0 drops out of the sum, so all its indices read the same cells. Broadcasting is that one fact used on purpose: an axis of size 1 has a single index, 0, so its stride was never used, and it can be set to 0 and the size raised to anything. The record changes and the storage does not. A tensor of shape `(3, 1)` expanded to `(2, 3, 4)` has 24 elements and still 3 cells.

The shape rule says when this is possible for several operands at once. Aligned at the right, every column must hold at most one size that is not 1. Each operand is then expanded to the column-wise result, and all of them have one shape, which is what a kernel requires.

The invariant to keep in mind: `expand` never changes which cell an existing index reads. Element `[i, 0]` of `c` and element `[k, i, j]` of `c.expand(2, 3, 4)` are the same cell for every `k` and `j`.

## Reference solution (Python)

```python
def broadcast_shapes(*shapes):
    shapes = [(shape,) if isinstance(shape, int) else tuple(shape) for shape in shapes]
    result = []
    for shape in shapes:
        ndim = max(len(result), len(shape))
        ours = [1] * (ndim - len(result)) + result
        theirs = [1] * (ndim - len(shape)) + list(shape)
        for i, (a, b) in enumerate(zip(ours, theirs)):
            if a != b and a != 1 and b != 1:
                raise RuntimeError(...)
        result = [b if a == 1 else a for a, b in zip(ours, theirs)]
    return tuple(result)
```

The shapes are folded into a running result one at a time. Both sides are padded with 1s on the left to a common length, which is the right alignment. The result of a column is `b if a == 1 else a`, not `max(a, b)`: a 1 beside a 0 gives 0. Folding is correct for any number of shapes because the running result holds, in each column, the size that is not 1 as soon as one shape has brought it.

```python
def expand(self, *sizes):
    sizes = _unpack(sizes)
    if len(sizes) < self.ndim:
        raise RuntimeError(...)
    shape, strides = [0] * len(sizes), [0] * len(sizes)
    for i in range(len(sizes) - 1, -1, -1):
        d = i - (len(sizes) - self.ndim)  # the axis of self under result axis i
        if d >= 0:
            size, stride = self.shape[d], self._strides[d]
        else:
            size = 1
            stride = shape[i + 1] * strides[i + 1] if i + 1 < len(sizes) else 0
        target = sizes[i]
        if target == -1:
            if d < 0:
                raise RuntimeError(...)
            target = size
        if size != target:
            if size != 1 or target < 0:
                raise RuntimeError(...)
            size, stride = target, 0  # one stored element serves the whole axis
        shape[i], strides[i] = size, stride
    return self._make_view(shape, strides, self._offset)
```

The loop runs over the axes of the result from the right. Each axis gets a starting size and stride, from `self` or as a new axis of size 1, and then one test decides between keeping and stretching. The loop has to run from the right for one reason: the starting stride of a new axis reads `shape[i + 1]` and `strides[i + 1]` of the result.

`broadcast_to` is `input.expand(size)`, and `broadcast_tensors` is `broadcast_shapes` of the shapes followed by one `expand` per tensor.

## Common mistakes

- **Alignment from the left** (`aligns_from_the_left`, `shapes_align_from_the_left`). Padding the shorter shape on the right makes `(2, 3, 4)` and `(4,)` an error and puts new axes at the end. Square test shapes hide half of this, which is why no test shape repeats a size.
- **The old stride kept on a stretched axis** (`expanded_axis_keeps_stride`). The shape is right and index 1 on the axis reads the next cell, or one outside the storage. `c.expand(2, 3, 4)` comes out with strides `(3, 1, 1)`.
- **A stretched new axis with the stride of `unsqueeze`** (`new_axis_stride_not_zero`). The starting stride of a new axis is only for an axis that stays at size 1. Once the size changes, the stride is 0 like any other stretched axis.
- **Stride 1 for a new axis of size 1** (`kept_new_axis_stride_one`). The values are right, since the stride of an axis of size 1 is never used. The record still differs from PyTorch's, and the tests compare records.
- **A copy** (`expand_copies`). Writing the elements out gives the right values and `numel()` cells. The first public case reports it as a copy, and the write test shows the difference: a write through one index is no longer seen at the others.
- **An axis that is not 1 stretched anyway** (`non_singleton_expanded`). With stride 0 on an axis of size 3, `expand` to size 4 silently reads the first slice four times. PyTorch raises, and so must `dyad`: there is no way to show 3 elements as 4.
- **`-1` on a new axis** (`minus_one_on_new_axis`), **too few sizes** (`fewer_sizes_accepted`). `-1` means "the size the axis has", and a new axis has none. Fewer sizes than axes would drop leading axes from the record.
- **The larger size per column** (`shapes_take_the_maximum`). `max` agrees with the rule until an axis of size 0 meets a 1. The result is 0: an empty tensor stays empty.
- **Pairwise `broadcast_tensors`** (`broadcast_tensors_pairwise`). Expanding each tensor against the first one gives tensors of different shapes when a later tensor brings a size the first two lack.
- **`self` for an expand that changes nothing** (`expand_unchanged_is_self`). PyTorch returns a new view, and code that later changes the record of a view must not change its source.

## Complexity

All four functions are $O(\text{ndim})$ per tensor and read no element. An expanded tensor costs one small record whatever its size. The cost appears when a kernel walks it: `numel()` steps over a handful of cells.

## In the wild

Put your `expand` beside PyTorch's. `Tensor.expand` ends in `inferExpandGeometryImpl` in `aten/src/ATen/ExpandUtils.cpp`, and the shape rule is `infer_size_impl` in the same file.

- **The same.** `inferExpandGeometryImpl` walks the target sizes from the last to the first. An axis the tensor has keeps its size and stride. A new leading axis starts with size 1 and stride `expandedSizes[i + 1] * expandedStrides[i + 1]`. `-1` takes the size the axis has and is an error for a new axis. A size that differs is legal only when the existing size is 1, and then the stride is set to 0. `infer_size_impl` walks two shapes from the right, takes a missing axis as 1, and gives a column the other size when one is 1. Its comment says that 1s map to the other size, even 0. Your two loops are these two functions.
- **Different.** PyTorch's operators do not call `expand` to prepare their operands. `TensorIteratorBase::build` in `aten/src/ATen/TensorIterator.cpp` computes the broadcast shape in `compute_shape` and then, in `compute_strides`, writes for every operand a row of strides over that shape, with 0 for each stretched axis and counted in bytes. No view object is made per operand. Your library makes one small `Tensor` per operand with `broadcast_tensors` and hands its record to the kernel. The numbers the loop sees are the same.
