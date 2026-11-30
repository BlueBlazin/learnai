## The idea

**Contiguity** is a property of a record. A tensor is contiguous when its row-major walk reads `numel()` consecutive cells in order. For one step along an axis to land exactly behind the block that the axes to its right cover, the stride of the axis must be the number of elements in that block. An axis of size 1 never takes a step, so its stride is not examined, and a tensor with no elements has no walk to get wrong.

**The strided copy** turns any record into a contiguous one. It is two walks of `strided_positions` side by side. Both views have one shape, so the `k`-th position of each walk belongs to the same index, and the invariant of the copy is that element `i` of the destination equals element `i` of the source for every index `i`, whatever the two layouts are.

## Reference solution (Python)

```python
def copy(self, dst, src):
    out, data = dst.buffer, src.buffer
    cast = _PYTHON_TYPE[out.typecode]
    for po, ps in zip(strided_positions(dst), strided_positions(src)):
        out[po] = cast(data[ps])
```

The kernel never looks at a shape or a stride itself. The cast is looked up from the typecode of the destination buffer, so `copy` converts between dtypes without being told either one. The lesson on dtypes builds `to(dtype)` on exactly that.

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

`is_contiguous` reads the record and nothing else: no offset, no storage, no element. A 0-d tensor has no axes, so the loop does not run and the answer is `True`.

`clone` allocates through `zeros`, so the destination is contiguous at offset 0 and its walk is `0, 1, 2, ...`. The front end computes two records and hands them over. It does not know what a buffer is, and the opaque device of the tests proves it.

## Common mistakes

- **Reading the source row-major** (`copy_reads_row_major`). Walking `dst` and taking consecutive cells of `src` from its offset copies the right cells for a contiguous source only. The clone of `v` in the statement comes out as `[1, 2, 3, 4, 5, 6]`.
- **Writing the destination row-major** (`copy_writes_row_major`). Every clone still passes, because a clone's destination is contiguous. The kernel is wrong all the same, and the in-place operations of a later lesson copy into views. The tests call `copy` directly with a strided destination and compare the whole buffer.
- **A copy without the cast** (`copy_skips_cast`). Between buffers of one dtype nothing shows. A float read from a float32 buffer and stored into an int64 buffer raises `TypeError`, where the kernel should store its truncation.
- **Size-1 axes not skipped** (`size_one_axes_not_skipped`). `x[:1].permute(1, 0)` has shape `(4, 1)` and strides `(1, 4)`. Its four elements are cells 0 to 3 in order, and a test that also compares the stride 4 calls it not contiguous and copies it.
- **Empty tensors not contiguous** (`empty_not_contiguous`). Without the early return, `x[:0].permute(1, 0)` fails the stride comparison, and PyTorch says it is contiguous.
- **Contiguous means offset 0** (`contiguous_needs_offset_zero`). Contiguity is about the order and spacing of the cells, not about where the block starts or who owns the storage. `x[1:]` is contiguous at offset 4.
- **`contiguous()` that always copies** (`contiguous_always_copies`). The values are right and the cost is a full copy on every defensive call. The tests assert that the same object comes back.
- **A clone that shares storage** (`clone_shares_storage`). A new record over the old storage has the right values until one of the two is written.
- **A clone that keeps the layout** (`clone_keeps_layout`). Copying the storage cell for cell and reusing the offset and strides gives an independent tensor that still is not contiguous and may hold cells it never reads.
- **A clone built from `tolist()`** (`clone_reads_elements`). It is correct on every device and makes one device call per element. On the counting device that is 24 reads where one `copy` is expected.

## Complexity

`is_contiguous` is $O(\text{ndim})$ and reads no element. A copy of $n$ elements is $O(n)$ time: two walks, each a constant amount of work per element. `contiguous()` on a contiguous tensor is $O(\text{ndim})$ and allocates nothing.

## In the wild

Put your copy beside PyTorch's. `Tensor.contiguous()` is `contiguous` in `aten/src/ATen/native/TensorProperties.cpp`: it returns `self` when the tensor is contiguous and `self.clone(memory_format)` otherwise. `clone` in `aten/src/ATen/native/TensorFactories.cpp` allocates the result and calls `copy_`, and `copy_impl` in `aten/src/ATen/native/Copy.cpp` builds a `TensorIterator` over the two tensors and hands it to the device's copy kernel.

- **The same.** The contiguity test is your loop. `_compute_contiguous` in `c10/core/Contiguity.h` returns true for `numel == 0`, then walks the axes from the last to the first with an `expected_stride` of 1, skips an axis whose size is 1, fails on the first stride that differs, and multiplies `expected_stride` by the size. `contiguous()` has your two branches.
- **Different.** PyTorch's copy has shortcuts that yours lacks. `copy_impl` skips the iterator entirely for a small copy between tensors of one dtype and the same dense layout, which is one `memcpy`. For the rest, `coalesce_dimensions` in `aten/src/ATen/TensorIterator.cpp` merges axes that are contiguous for both operands, so a copy between two contiguous tensors is a single loop over one axis of `numel` elements.

The difference in `clone()` that the statement names is visible in the same function. With no memory format given, `clone` allocates the result with the sizes and strides of the source when the source `is_non_overlapping_and_dense`, and a comment there says that copying all strides is marginally faster than allocating a fresh layout. `m.permute(1, 0).clone()` keeps strides `(1, 3)` there. Yours is always row-major.
