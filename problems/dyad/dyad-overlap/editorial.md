## The idea

A write through a tensor is safe when every element has a cell of its own and no input of the operation lives in those cells. Both conditions are about cells, and a record does not list its cells. Finding out exactly would mean walking them, which costs as much as the operation the check is meant to guard.

PyTorch's answer is to ask a question the record can answer. A tensor is **non-overlapping and dense** when its cells are one unbroken block, each used once. That property is decided from the shape and the strides in a handful of comparisons. Once two tensors are known to be blocks, whether they overlap is a comparison of two ranges.

Everything that is not a block gets the answer "too hard", with one exception: a stride of 0 on an axis of two or more elements proves that cells are shared, and it costs nothing to see. The checks are therefore one-sided. A refusal means that cells are shared, though not always that the result would have been wrong: `row` and `row[0]` of the statement are refused. A pass means only that no sharing was found.

The invariant behind the dense test: after the axes with the smallest strides have been accepted, they cover `expected` consecutive cells from the offset. The next axis repeats that run. Its stride must be exactly `expected`. With a smaller stride two copies of the run share cells, and with a larger one there is a gap between them.

## Reference solution (Python)

```python
def _is_non_overlapping_and_dense(t):
    if 0 in t.shape:
        return True
    expected = 1
    for stride, size in sorted((s, n) for n, s in zip(t.shape, t._strides) if n >= 2):
        if stride != expected:
            return False
        expected *= size
    return True
```

Sorting the `(stride, size)` pairs puts the fastest axis first. A 0-d tensor and a tensor whose axes all have size 1 leave nothing to test and are dense. A tensor with no elements has no cell to share, and PyTorch answers `True` for it before any stride is read. Two axes with the same stride cannot both pass, because the second one would need the first stride times a size of 2 or more.

```python
def _check_no_internal_overlap(t):
    if 0 not in t.shape and any(s == 0 and n > 1 for n, s in zip(t.shape, t._strides)):
        raise RuntimeError(...)
```

A dense tensor with elements has no stride 0 on an axis of two or more, so the "no" answer and the "too hard" answer need not be told apart there: both return. An empty tensor is the exception. `dd.zeros(1, 1).expand(0, 3)` has strides `(0, 0)` and an axis of size 3, and it is dense, so the test for elements comes first.

```python
def _check_no_partial_overlap(dst, src):
    if dst is src or dst._storage is not src._storage or dst.numel() == 0 or src.numel() == 0:
        return
    if not (_is_non_overlapping_and_dense(dst) and _is_non_overlapping_and_dense(src)):
        return
    dst_end, src_end = dst._offset + dst.numel(), src._offset + src.numel()
    if dst._offset == src._offset and dst_end == src_end:
        partial = dst._strides != src._strides
    else:
        partial = dst._offset < src_end and src._offset < dst_end
    if partial:
        raise RuntimeError(...)
```

The test `dst is src` mirrors PyTorch and changes no answer: one tensor passed twice has equal blocks and equal strides, or is not dense, or is empty.

## Common mistakes

- **Dense read as contiguous** (`dense_is_contiguous`). Testing the axes from the right calls `x.mT` not dense. The partial check then gives up on `x` and `x.mT` as too hard, and `x.add_(x.mT)` is let through.
- **Gaps allowed** (`dense_allows_gaps`). With `stride >= expected`, `x[::2]` and `x[:, 1:3]` count as dense. Their ranges are then compared as if they were blocks, and interleaved views that share nothing are refused.
- **Axes of size 1 counted** (`dense_counts_size_one_axes`). `x[:1]` has strides `(4, 1)`. The 4 is never multiplied by anything but 0.
- **Walking the cells** (`dense_by_walking_cells`). Counting up along the cells in stride order gives the right answer in time proportional to the tensor. The check then costs what the operation costs.
- **Any stride of 0 refused** (`internal_refuses_size_one_axis`). A new axis of size 1 can carry the stride 0 and shares nothing.
- **Too hard read as yes** (`internal_refuses_everything_not_dense`). A stepped slice and a column are not dense and have no internal overlap. Refusing them forbids `x[:, 0] += 1`.
- **Counting cells of the storage** (`internal_by_storage_size`). "More elements than the storage has cells" catches `dd.tensor([1.0, 2.0, 3.0]).expand(2, 3)` and misses the same expansion of a row of a larger tensor.
- **Equal blocks always pass** (`partial_equal_blocks_pass`). `x` and `x.mT` cover the same twelve cells. Element `(0, 1)` of `x` is cell 1, and of `x.mT` cell 4.
- **Equal blocks compared by shape** (`partial_equal_blocks_by_shape`). For a square tensor and its transpose the shapes agree and the strides do not.
- **Equal blocks compared by shape and strides** (`partial_equal_blocks_need_equal_shapes`). `v.view(6, 1)` and its `.mT` have the shapes `(6, 1)` and `(1, 6)` and the same strides `(1, 1)`. PyTorch compares the strides and nothing else.
- **An empty tensor tested by its strides** (`empty_tested_by_strides`). A record with a 0 in its shape and odd strides is still dense, and a stride of 0 next to an axis of size 3 shares nothing when there is no element.
- **Only an input behind the output refused** (`partial_only_input_behind`). A loop that runs forward only harms an input that starts before the output. PyTorch promises no order for its loops and refuses both directions.
- **Touching blocks refused** (`partial_touching_blocks`). The ranges are half-open.
- **No dense test before the ranges** (`partial_without_dense_test`). For `v[::2]` the range from the offset over `numel()` cells is not what the view covers.
- **Storages not compared** (`partial_ignores_storage`), and **empty tensors not let through** (`partial_empty_counts`). An empty slice has an offset and no cells.

## Complexity

Each check is $O(d \log d)$ for $d$ axes, from the sort, and reads no cell. The number of elements enters only as a product of sizes.

## In the wild

Put your three functions beside `aten/src/ATen/MemoryOverlap.cpp` and `_compute_non_overlapping_and_dense` in `c10/core/Contiguity.h`.

- **The same three answers.** `has_internal_overlap` returns one of `MemOverlap::No`, `Yes`, and `TooHard`, and `assert_no_internal_overlap` raises only on `Yes`. `get_overlap_status` returns `Full`, `Partial`, `No`, or `TooHard`, and `assert_no_partial_overlap` raises only on `Partial`. Your early exits are those return statements.
- **The same dense test.** PyTorch sorts a permutation of the axes by stride, with the comment "leaving 0 and 1 sized dims at the end of the array", and walks it with a variable named `require_stride`.
- **A cached flag.** PyTorch does not run the test when the check is made. `TensorImpl` computes the flag whenever sizes and strides are set and stores it next to the contiguity flag, as `is_contiguous_ || compute_non_overlapping_and_dense()`. That "or" is why an empty tensor is dense in PyTorch whatever its strides: an empty tensor is contiguous.
- **Bytes, not elements.** The ranges in `get_overlap_status` are byte addresses: the data pointer, and that plus `numel() * itemsize()`. A comment there says that comparing storages and not raw pointers "reduces precision".
- **Where it is called.** `TensorIteratorBase::compute_mem_overlaps` in `aten/src/ATen/TensorIterator.cpp` asserts no internal overlap for each output, and no partial overlap for each pair of an output and an input that is not the same tensor object. `TensorIteratorBase::build` calls it third, after `populate_operands` and `mark_outputs` and before `compute_shape` broadcasts the shapes, and an operation can switch it off. The next lesson meets one that does.
