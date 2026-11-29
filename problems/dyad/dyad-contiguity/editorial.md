## The idea

Two things are built here, and the second depends on nothing but the address formula.

**Contiguity** is a property of a record. A tensor is contiguous when its row-major walk reads `numel()` consecutive cells in order. For one step along an axis to land exactly behind the block that the axes to its right cover, the stride of the axis must be the number of elements in that block. An axis of size 1 never takes a step, so its stride is not examined, and a tensor with no elements has no walk to get wrong.

**The strided loop** produces the row-major walk of any record. It keeps the invariant

$$
\text{position} = \text{offset} + \sum_d \text{index}[d] \cdot \text{strides}[d]
$$

by changing one index and one term at a time. Advancing axis `d` adds `strides[d]`. An axis that has reached its size has had its stride added `size` times since it was last 0, so setting it back to 0 subtracts `shape[d] * strides[d]`. No other axis is involved in a reset, and that is the whole reason the carry is easy to get wrong: the two numbers in the product belong to the axis that overflowed, and the stride that is added next belongs to its left neighbor.

A copy is two such walks side by side. Both views have one shape, so the `k`-th position of each walk belongs to the same index.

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

```python
def fill(self, dst, value):
    out = dst.buffer
    value = _PYTHON_TYPE[out.typecode](value)
    for position in strided_positions(dst):
        out[position] = value

def copy(self, dst, src):
    out, data = dst.buffer, src.buffer
    cast = _PYTHON_TYPE[out.typecode]
    for po, ps in zip(strided_positions(dst), strided_positions(src)):
        out[po] = cast(data[ps])
```

The kernels are the only code in the lesson that indexes a buffer. The cast is looked up from the typecode of the destination buffer, so `copy` converts between dtypes without being told either one. Lesson 8 builds `to(dtype)` on exactly that.

```python
def is_contiguous(self):
    if self.numel() == 0:
        return True
    expected = 1
    for size, stride in zip(reversed(self.shape), reversed(self._strides)):
        if size == 1:
            continue
        if stride != expected:
            return False
        expected *= size
    return True

def clone(self):
    out = zeros(self.shape, dtype=self.dtype, device=self._storage.device)
    self._storage.device.copy(out._operand(), self._operand())
    return out

def contiguous(self):
    return self if self.is_contiguous() else self.clone()
```

`clone` allocates through `zeros`, so the destination is contiguous at offset 0 and its walk is `0, 1, 2, ...`. The front end computes two records and hands them over. It does not know what a buffer is, and the opaque device of the tests proves it.

The factories are bookkeeping around `Storage(device, dtype, size=n)`, which allocates zeros, and the `fill` kernel. `arange` counts its elements first and builds them as `start + i * step`:

```python
whole = all(isinstance(value, int) for value in (start, end, step))
count = -((start - end) // step) if whole else math.ceil((end - start) / step)
if dtype is None:
    dtype = int64 if whole else float32
if dtype is int64:
    start, step = int(start), int(step)
return tensor([start + i * step for i in range(count)], dtype=dtype, device=device)
```

The count is one division in Python floats, which are doubles, and that is PyTorch's rule: the size of a float32 range is also computed in double precision. For three ints the reference counts in integers, which gives the same number without a float. The truncation for int64 comes after the count, so `arange(0.5, 3, 0.7, dtype=dd.int64)` is four elements of `0 + i * 0`. The checks before these lines refuse a `step` without an `end`, `dtype=dd.bool`, a step of 0, and an `end` on the wrong side.

The elements are where the reference and PyTorch part in the last bit. PyTorch 2.15 does not round `start + i * step` from double precision for every element: `arange(0, 2, 0.1)` differs from that at indices 9, 13, and 14 by one float32 step, and float64 ranges differ in the same way. Over 6,000 random ranges the largest difference was 3e-7 of the value for float32 and 6e-15 for float64, and the count never differed. That is why the tests compare float elements with a tolerance and the count exactly.

## Common mistakes

- **A reset with the neighbor's size** (`carry_resets_wrong_axis`). Subtracting `strides[d] * shape[d - 1]` is right whenever the two axes have the same size, so every square matrix passes. For shape `(2, 3)` and strides `(3, 1)` the walk goes `0, 1, 2, 4` where the fourth position is 3.
- **A reset that is one step short** (`reset_one_step_short`). The index went from 0 to `size`, which is `size` advances, not `size - 1`. The last of them took the position to a cell that is not an element, and it has to be taken back with the rest.
- **`range` with a stride of 0** (`stride_zero_breaks_range`). Handing the last axis to `range` is a good idea, and it raises `ValueError` on the first operand of lesson 6 whose last axis is broadcast.
- **Visiting a view that has no elements** (`zero_size_axis_yields_offset`). An odometer yields its starting position before it looks at any size. A shape with a 0 in it must yield nothing, or `clone()` of an empty tensor writes into a buffer of zero cells.
- **Reading the source row-major** (`copy_reads_row_major`). Walking `dst` and taking consecutive cells of `src` from its offset copies the right cells for a contiguous source only. The clone of `v` in the statement comes out as `[1, 2, 3, 4, 5, 6]`.
- **Writing the destination row-major** (`copy_writes_row_major`). Every clone still passes, because a clone's destination is contiguous. The kernel is wrong all the same, and lesson 10 copies into views. The tests call `copy` directly with a strided destination and compare the whole buffer.
- **Size-1 axes not skipped** (`size_one_axes_not_skipped`). `x[:1].permute(1, 0)` has shape `(4, 1)` and strides `(1, 4)`. Its four elements are cells 0 to 3 in order, and a test that also compares the stride 4 calls it not contiguous and copies it.
- **Empty tensors not contiguous** (`empty_not_contiguous`). Without the early return, `x[:0].permute(1, 0)` fails the stride comparison, and PyTorch says it is contiguous.
- **Contiguous means offset 0** (`contiguous_needs_offset_zero`). Contiguity is about the order and spacing of the cells, not about where the block starts or who owns the storage. `x[1:]` is contiguous at offset 4.
- **`contiguous()` that always copies** (`contiguous_always_copies`). The values are right and the cost is a full copy on every defensive call. The tests assert that the same object comes back.
- **A clone that shares storage** (`clone_shares_storage`). A new record over the old storage has the right values until one of the two is written.
- **A clone that keeps the layout** (`clone_keeps_layout`). Copying the storage cell for cell and reusing the offset and strides gives an independent tensor that still is not contiguous and may hold cells it never reads.
- **A clone built from `tolist()`** (`clone_reads_elements`). It is correct on every device and makes one device call per element. On the counting device that is 24 reads where one `copy` is expected.
- **`full` always float32** (`full_always_float32`), **`arange` with a floor** (`arange_floors_count`), **`arange` typed by `start`** (`arange_dtype_from_start`). `full((2,), 3)` is int64. `arange(0, 5, 2)` has three elements. `arange(0, 5, 2.0)` is float32, because one float among the three arguments is enough.
- **`arange` that counts by adding** (`arange_counts_by_adding`). `while value < end: value += step` is the definition most people have in mind, and it is exact for ints. With floats every addition rounds: ten additions of `0.1` give `0.9999999999999999`, which is below 1, so `arange(0, 1, 0.1)` gets an eleventh element. In `arange(1, 1.3, 0.1)` the sum overshoots, and the loop stops at three elements where PyTorch has four.
- **int64 by casting the elements** (`arange_int64_casts_elements`). Computing `0.5 + i * 0.7` and truncating each element gives `[0, 1, 1, 2]`. PyTorch truncates `start` and `step` once and gets `[0, 0, 0, 0]`.
- **A negative size found on the product** (`negative_size_by_product`). `zeros(-2, -3)` has a product of 6 and `zeros(-1, 0)` a product of 0. Each size has to be tested by itself.

## Complexity

`is_contiguous` is $O(\text{ndim})$. `strided_positions` does a constant amount of work per element plus one carry per run of the last axis, so a copy of $n$ elements is $O(n)$ time and, being a generator, $O(\text{ndim})$ extra memory. The address formula evaluated per element would cost $O(n \cdot \text{ndim})$ multiplications.

## In the wild

Put your copy beside PyTorch's. `Tensor.contiguous()` is `contiguous` in `aten/src/ATen/native/TensorProperties.cpp`: it returns `self` when the tensor is contiguous and `self.clone(memory_format)` otherwise. `clone` in `aten/src/ATen/native/TensorFactories.cpp` allocates the result and calls `copy_`, and `copy_impl` in `aten/src/ATen/native/Copy.cpp` builds a `TensorIterator` over the two tensors and hands it to the device's copy kernel.

- **The same.** The contiguity test is your loop. `_compute_contiguous` in `c10/core/Contiguity.h` returns true for `numel == 0`, then walks the axes from the last to the first with an `expected_stride` of 1, skips an axis whose size is 1, fails on the first stride that differs, and multiplies `expected_stride` by the size. `contiguous()` has your two branches.
- **Different.** PyTorch does not walk the axes in the order the user sees. `TensorIteratorBase::build` in `aten/src/ATen/TensorIterator.cpp` calls `reorder_dimensions`, which sorts the axes by stride so that the smallest stride is the innermost loop even for a permuted tensor, and then `coalesce_dimensions`, which merges adjacent axes that are contiguous for every operand. A copy between two contiguous tensors becomes a single loop over one axis of `numel` elements. The kernel itself is a 1-d loop of the form `loop(char** data, const int64_t* strides, int64_t n)`: a pointer and a stride per operand, and a count. `copy_impl` also skips the iterator entirely for a small copy between tensors of one dtype and the same dense layout, which is one `memcpy`.

Your `strided_positions` has the same structure in small: a fast inner run and an odometer over the rest. It always takes the last axis as the inner run. For `x.permute(1, 0)` that run jumps `4` cells at a time while a run along the other axis would be consecutive in memory. PyTorch reorders so that the inner loop moves through memory in the smallest steps available. It can do so because an elementwise operation does not care in which order the elements are visited, as long as all operands are visited in the same one.

The difference in `clone()` that the statement names is visible in the same function. With no memory format given, `clone` allocates the result with the sizes and strides of the source when the source `is_non_overlapping_and_dense`, and a comment there says that copying all strides is marginally faster than allocating a fresh layout. `m.permute(1, 0).clone()` keeps strides `(1, 3)` there. Yours is always row-major.
