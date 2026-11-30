## The idea

A kernel has to visit the elements of a view in row-major order, whatever the record of the view is. The strided loop produces that walk from the record alone. It keeps the invariant

$$
\text{position} = \text{offset} + \sum_d \text{index}[d] \cdot \text{strides}[d]
$$

by changing one index and one term at a time. Advancing axis `d` adds `strides[d]`. An axis that has reached its size has had its stride added `size` times since it was last 0, so setting it back to 0 subtracts `shape[d] * strides[d]`. No other axis is involved in a reset, and that is the whole reason the carry is easy to get wrong: the two numbers in the product belong to the axis that overflowed, and the stride that is added next belongs to its left neighbor.

## Reference solution (Python)

```python
def strided_positions(view):
    _, offset, shape, strides = view
    if 0 in shape:
        return
    if not shape:
        yield offset
        return
    *outer_shape, n = shape
    *outer_strides, step = strides
    index = [0] * len(outer_shape)
    row = offset
    while True:
        yield from range(row, row + n * step, step) if step else itertools.repeat(row, n)
        for d in reversed(range(len(outer_shape))):
            index[d] += 1
            row += outer_strides[d]
            if index[d] < outer_shape[d]:
                break
            index[d] = 0
            row -= outer_strides[d] * outer_shape[d]
        else:
            return  # the carry ran off the left end: every element was visited
```

This is the odometer of the statement with the last wheel taken out of the loop. The last axis never needs a reset computed for it, because its whole turn is known in advance: `n` positions `step` apart, starting at `row`. `range` produces that run inside the interpreter's C code, which matters when the last axis is long. `row` is the position of the first element of the current run, and the odometer over the outer axes moves `row` exactly as the statement describes.

The reference therefore has one line about stride 0 that the plain odometer does not need: `range` refuses a step of 0, so a run with `step == 0` is `row` repeated `n` times. On the outer axes a stride of 0 goes through the ordinary arithmetic, adding 0 and taking back 0.

The `for ... else` is the end test. The `else` branch runs only when the loop was not left by `break`, which means every outer axis overflowed. A 1-d view has no outer axes, so the loop body never runs and the walk ends after one run.

The plain odometer, with every axis in the loop and one `yield position` per move, is equally correct and passes every case.

```python
def fill(self, dst, value):
    out = dst.buffer
    value = _PYTHON_TYPE[out.typecode](value)
    for position in strided_positions(dst):
        out[position] = value
```

The kernel is the only code in the lesson that indexes a buffer. The cast is looked up from the typecode of the buffer, so the kernel needs no dtype argument, and it is applied once, not once per cell. The kernel does not touch a version counter: it is handed a buffer, not a storage, and counting writes stays the front end's job.

## Common mistakes

- **A reset with the neighbor's size** (`carry_resets_wrong_axis`). Subtracting `strides[d] * shape[d - 1]` is right whenever the two axes have the same size, so every square matrix passes. For shape `(2, 3)` and strides `(3, 1)` the walk goes `0, 1, 2, 4` where the fourth position is 3.
- **A reset that is one step short** (`reset_one_step_short`). The index went from 0 to `size`, which is `size` advances, not `size - 1`. The last of them took the position to a cell that is not an element, and it has to be taken back with the rest.
- **`range` with a stride of 0** (`stride_zero_breaks_range`). Handing the last axis to `range` is a good idea, and it raises `ValueError` on the first broadcast operand whose last axis has stride 0.
- **Visiting a view that has no elements** (`zero_size_axis_yields_offset`). An odometer yields its starting position before it looks at any size. A shape with a 0 in it must yield nothing, or a `fill` of an empty view writes a cell it does not cover.
- **A 0-d view with no elements** (`zero_d_yields_nothing`). No axes is not the same as an axis of size 0. The product of no sizes is 1: a 0-d view has one element, at its offset.
- **A fill that ignores the strides** (`fill_ignores_strides`). Writing `numel` consecutive cells from the offset is right for a contiguous view only. Through the `View` of `v` in the statement it writes cells 1 to 6 where cells 1, 3, 5, 7, 9, and 11 belong to `v`.
- **A fill without the cast** (`fill_skips_cast`). An `array.array` of int64 or bool refuses a Python float, so `fill(dst, 2.7)` raises `TypeError` where it should store `2` or `True`.

## Complexity

`strided_positions` does a constant amount of work per element plus one carry per run of the last axis, so a walk over $n$ elements is $O(n)$ time and, being a generator, $O(\text{ndim})$ extra memory. The address formula evaluated per element would cost $O(n \cdot \text{ndim})$ multiplications.

## In the wild

PyTorch's `fill_` is `fill_out` in `aten/src/ATen/native/Fill.cpp`. It builds a `TensorIterator` with the tensor as its one output and hands it to the device's fill kernel, which on the CPU is `fill_kernel` in `aten/src/ATen/native/cpu/FillKernel.cpp`. The iterator, `TensorIteratorBase` in `aten/src/ATen/TensorIterator.cpp`, is PyTorch's strided loop, and every elementwise kernel, copy, and reduction runs on it.

- **The same.** The kernel sees a pointer and a stride per operand and a count, and moves each pointer by its stride. `serial_for_each` in that file collects the base pointer and the strides of every operand and runs the loop over the shape. Nothing in the kernel knows which view operations produced the record.
- **Different.** PyTorch does not walk the axes in the order the user sees. `TensorIteratorBase::reorder_dimensions` sorts the axes by stride so that the smallest stride is the innermost loop, also for a permuted tensor, and `coalesce_dimensions` merges two adjacent axes when `shape[n] * stride[n] == stride[n + 1]` holds for every operand, or when either has size 1. A fill of a contiguous tensor becomes one loop over one axis of `numel` elements. `for_each` then splits a large range across threads.

Your `strided_positions` has the same structure in small: a fast inner run and an odometer over the rest. It always takes the last axis as the inner run. For a transposed matrix that run jumps a whole row of cells at a time while a run along the other axis would be consecutive in memory. PyTorch reorders so that the inner loop moves through memory in the smallest steps available. It can do so because an elementwise operation does not care in which order the elements are visited, as long as all operands are visited in the same one. Your function always walks in row-major order, which is one order that all operands of a kernel share.
