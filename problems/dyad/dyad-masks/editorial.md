## The idea

`where` completes the elementwise family. A unary kernel walks two records and a binary kernel three. This one walks four, and what it does at each step is simpler than arithmetic: it reads a flag and copies one of two cells. The front end is `_binary_op` again with the condition added to the broadcast and left out of the promotion.

Because `where` copies and never computes, the element it does not take cannot leak into the result. That property is what `masked_fill` is built on: the value is a 0-d tensor, broadcasting gives it stride 0, and `where` picks between it and `self`. No new loop is needed.

`nonzero` is different in kind. Until now the shape of every result followed from the shapes of the operands, so the front end could allocate first and hand the device a destination. The shape `(count, ndim)` depends on the values. The front end cannot stay on its side of the line: it asks the device for the elements once, as one download, and works on the host.

## Reference solution (Python)

```python
def where(self, dst, condition, a, b):
    out, c, x, y = dst.buffer, condition.buffer, a.buffer, b.buffer
    walk = zip(*map(strided_positions, (dst, condition, a, b)))
    for po, pc, pa, pb in walk:
        out[po] = x[pa] if c[pc] else y[pb]
```

```python
def where(condition, input, other):
    if condition.dtype is not bool:
        raise RuntimeError(...)
    dtype = result_type(input, other)
    for x in (input, other):
        if not isinstance(x, Tensor):
            _check_number(x, dtype)
    device = _common_device(condition, *[x for x in (input, other) if isinstance(x, Tensor)])
    input, other = (
        x.to(dtype) if isinstance(x, Tensor) else tensor(x, dtype=dtype, device=device)
        for x in (input, other)
    )
    condition, input, other = broadcast_tensors(condition, input, other)
    out = zeros(condition.shape, dtype=dtype, device=device)
    device.where(out._operand(), condition._operand(), input._operand(), other._operand())
    return out
```

The condition is always a tensor, so it always supplies a device, and two Python numbers are fine as `input` and `other`.

```python
def masked_fill(self, mask, value):
    if mask.dtype is not bool:
        raise RuntimeError(...)
    if isinstance(value, Tensor):
        if value.ndim != 0:
            raise RuntimeError(...)
        value = value.item()
    _check_number(value, self.dtype)
    value = tensor(value, dtype=self.dtype, device=self._storage.device)
    return where(mask, value, self)
```

The value is a 0-d tensor of the dtype of `self`, so `result_type` inside `where` is that dtype and nothing is promoted. A value tensor with axes is refused before `where` could broadcast it: `masked_fill` fills with one value, and a tensor of values is what `where` is for. `2.7` was already truncated to 2 when the 0-d int64 tensor was made.

```python
def nonzero(self):
    flags = (self != 0)._storage.tolist()
    every_index = itertools.product(*map(range, self.shape))
    rows = [index for index, flag in zip(every_index, flags) if flag]
    flat = [i for index in rows for i in index]
    storage = Storage(self._storage.device, int64, values=flat)
    return Tensor(storage, (len(rows), self.ndim))
```

`self != 0` is a new tensor, so its storage is exactly its elements in the row-major order of `self`, whatever the strides of `self` were: the comparison kernel has already done the strided walk. `itertools.product` over the ranges of the shape produces the indices in the same order. For a 0-d tensor it produces one empty index, which gives the shape `(1, 0)` or `(0, 0)`. A nan is unequal to 0 and `-0.0` is equal to it, which is IEEE comparison doing the work.

## Common mistakes

- **Operands read as contiguous** (`where_kernel_reads_row_major`). The mistake of the binary kernel, with one more buffer to get wrong. A broadcast value with stride 0 is read past its one cell.
- **Selection as arithmetic** (`where_by_arithmetic`). $c \cdot a + (1 - c) \cdot b$ agrees with `where` on finite numbers. With an `inf` in the element that is not taken, $0 \cdot \infty$ is nan, and `masked_fill(mask, -inf)` built on it returns nan everywhere the mask is false.
- **The dtype of `input`** (`where_typed_as_input`). `where(c, x, 2.5)` for an int64 `x` must be float32.
- **A condition that is cast** (`where_casts_condition`). Accepting an int64 condition hides the bug where the operands were passed in the wrong order.
- **A fill value that promotes** (`masked_fill_promotes`). Passing the Python number straight to `where` turns an int64 tensor filled with `2.7` into float32.
- **`where` arguments swapped** (`masked_fill_inverted`). The value lands where the mask is false.
- **A value that is broadcast** (`masked_fill_broadcasts_value`). Passing a value tensor on to `where` accepts `x.masked_fill(mask, row)` and fills each column with another number. PyTorch refuses every value tensor that has an axis.
- **The device of the condition** (`where_device_of_condition`). Taking the device from the condition alone skips the check that all three are on one device, and the kernel is handed a buffer of another device.
- **Filling in place** (`masked_fill_in_place`). Handing the record of `self` to the kernel as the destination is PyTorch's `masked_fill_`, another operation. The caller's tensor changes under a name that promises a copy.
- **Storage order** (`nonzero_reads_storage_order`). Downloading the storage of `self` and unraveling positions is right for a tensor that owns a contiguous storage and wrong for every view. The intuition check is this case.
- **One row per axis** (`nonzero_transposed`). The shape `(ndim, count)` is what indexing with separate index tensors wants. `nonzero` returns `(count, ndim)`.
- **`> 0` for "nonzero"** (`nonzero_only_positive`). Negative numbers and nan are nonzero.
- **Reading element by element** (`nonzero_reads_elements`). `self.tolist()` gives the right rows with one device read per element. On a device where a read is a round trip that is the whole cost of the operation, many times over.
- **A download per element** (`nonzero_downloads_per_element`). Calling `Storage.tolist()` inside the loop over the elements makes no `read` and moves the whole buffer once for each element.
- **The default device** (`nonzero_default_device`). The rows are built on the host, and it is easy to forget to upload them to the device of `self`.

## Complexity

`where` and `masked_fill` are one kernel call of $O(n)$ and $n$ new cells. `nonzero` is one comparison kernel of $O(n)$, one download of $n$ flags, $O(n \cdot \text{ndim})$ work on the host, and one upload of $\text{count} \cdot \text{ndim}$ integers.

## In the wild

Put your `where` beside `where_self_out` in PyTorch's `aten/src/ATen/native/TensorCompare.cpp`, and your `nonzero` beside `nonzero_out_cpu` in `aten/src/ATen/native/TensorAdvancedIndexing.cpp`.

- **`where`, the same.** PyTorch checks the condition with the message "where expected condition to be a boolean tensor", computes `result_type(self, other)`, casts each of the two with `.to(result_type)` when its dtype differs, and builds one iterator with the output, the condition, and the two inputs, in that order, before it calls `where_kernel`. The overloads that take numbers turn them into 0-d tensors of the result type first. That is your function line for line.
- **`nonzero`, different.** PyTorch never leaves the device's side. It runs two passes over the input. The first counts the nonzero elements, per thread. Then the result is resized to `(total_nonzero, ndim)` and given the strides `(1, total_nonzero)`, under the comment "Default to fortran-contiguous output", so that each axis's column of indices is one dense run. The second pass walks the input again and writes the indices, advancing them with a carry loop: an odometer like your `strided_positions`. `dyad` has no counting kernel, so it moves the flags to the host instead.

`masked_fill` in PyTorch is the in-place `masked_fill_` applied to a clone of the expanded input, where `dyad` builds the out-of-place form from `where`.
