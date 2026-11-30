## The idea

A read with index tensors computes the storage positions of the selected elements and hands them to `take`. A write computes the same positions and hands them to a kernel that goes the other way: `put(dst_buffer, positions, src)` stores `src[i]` in the cell `positions[i]`. Nothing about positions is new. Both `x[index] = value` and `x.index_put_(indices, values, accumulate=...)` call `_split_index` and `_index_positions`, the same two functions `_getitem_tensors` calls.

What is new is that a position can appear more than once. Reading the same cell twice is harmless. Writing it twice forces a choice, and there are two honest ones. A plain write keeps one of the values sent to that cell, and which one is unspecified so that a parallel backend does not have to promise an order. An accumulating write adds every value to the cell, so the final total does not depend on order (for floats, up to rounding).

The invariant: `positions` and `value` have one shape when the kernel runs, element `i` of `value` goes to cell `positions[i]` in `t._storage.buffer`, no other cell changes, and every check runs before any cell or `_version` is touched.

## Reference solution (Python)

```python
def put(self, dst_buffer, positions, src):
    index, data = positions.buffer, src.buffer
    for pp, ps in zip(strided_positions(positions), strided_positions(src)):
        dst_buffer[index[pp]] = data[ps]

def put_add(self, dst_buffer, positions, src):
    index, data = positions.buffer, src.buffer
    is_bool = dst_buffer.typecode == bool.typecode
    for pp, ps in zip(strided_positions(positions), strided_positions(src)):
        value = dst_buffer[index[pp]] + data[ps]
        try:
            dst_buffer[index[pp]] = value > 0 if is_bool else value
        except OverflowError:
            dst_buffer[index[pp]] = _wrap_int64(value)
```

Both kernels walk `positions` and `src` side by side through `strided_positions`, so transposed, stepped, and expanded views work without a copy. `put_add` reads `dst_buffer[index[pp]]` again on every step, which is why repeated positions accumulate. For a bool buffer, storing `value > 0` keeps every cell at `0` or `1` (logical or) instead of letting counts accumulate past `1`. For an int64 buffer, catching `OverflowError` and applying `_wrap_int64` matches PyTorch's two's-complement wraparound.

```python
def _index_put(t, index, value, kernel):
    source, indices = _split_index(t, index)
    positions = _index_positions(source, indices)
    if value.dtype is not t.dtype:
        raise RuntimeError(...)
    device = _common_device(t, value)
    _check_no_overlap(
        t, value, *[item for item in index if isinstance(item, Tensor) and item.dtype is int64]
    )
    try:
        value = value.expand(positions.shape)
    except RuntimeError:
        raise RuntimeError(...) from None
    getattr(device, kernel)(t._storage.buffer, positions._operand(), value._operand())
    t._storage._version += 1
```

`_index_put` is the single write path. `_split_index` and `_index_positions` validate the index and produce the int64 positions tensor. After checking dtype, device, and overlap (against the original `value` and every int64 index tensor in `index`), `expand` brings `value` to the shape of `positions` with stride 0 on stretched axes, copying nothing. One kernel call writes the storage, and `_version` increments last so a raised error leaves both untouched.

```python
def _setitem_tensors(self, index, value):
    if isinstance(value, Tensor):
        while value.ndim > 0 and value.shape[0] == 1:
            value = value[0]
    else:
        _check_number(value, self.dtype, unpack=True)
        value = tensor(value, dtype=self.dtype, device=self._storage.device)
    _index_put(self, index, value, "put")

def index_put_(self, indices, values, accumulate=False):
    _check_tensor_list(indices, "index_put_(): argument 'indices'")
    _check_tensor(values, "index_put_(): argument 'values'")
    if not isinstance(accumulate, builtins.bool):
        raise TypeError("index_put_(): argument 'accumulate' must be bool")
    if not indices:
        raise RuntimeError("index_put_(): expected at least one index tensor")
    _index_put(self, tuple(indices), values, "put_add" if accumulate else "put")
    return self
```

The two entry points differ only in how they prepare the arguments. Assignment accepts Python numbers (validated by `_check_number` and turned into a 0-d tensor of `self.dtype`) and strips every leading axis of size 1 from a tensor `value` before expanding. `index_put_` takes a non-empty list or tuple of tensors, a tensor `values` without stripping leading size-1 axes, and a bool `accumulate` flag that selects `"put_add"` or `"put"`, then returns `self`.

In `Tensor.__setitem__`, replacing the hand-off line `raise NotImplementedError  # dyad-index-put` with `return self._setitem_tensors(index, value)` connects bracket assignment to `_setitem_tensors`.

## Common mistakes

- **Writing into a copy** (`setitem_writes_a_copy`). `x[index]` with index tensors returns a copy, so writing into it leaves `x` unchanged.
- **Accumulating without `put_add`** (`accumulate_ignored`, `accumulate_reads_then_writes`, `put_add_overwrites`). Ignoring `accumulate`, reading `x[indices] + values` and writing back, or reading from a snapshot of the buffer all drop contributions when an index repeats.
- **Assuming row-major operands in `put`** (`put_ignores_src_strides`, `put_ignores_position_strides`). Broadcast values have stride 0, and strided views have non-contiguous strides and nonzero offsets.
- **No wrap or wrong bool sum in `put_add`** (`put_add_does_not_wrap`, `put_add_counts_in_bool`). Unwrapped int64 sums raise `OverflowError` on the underlying array, and adding bools as integers leaves values above 1 in the buffer.
- **Leading size-1 axes handled in the wrong place** (`leading_ones_kept`, `index_put_drops_leading_ones`). PyTorch drops leading size-1 axes in `x[index] = value`, not in `x.index_put_(indices, values)`.
- **Unchecked numbers, wrong value dtype, or missing broadcast** (`number_not_checked`, `setitem_casts_a_tensor`, `setitem_value_not_broadcast`). A non-tensor value that is not a valid number must raise, a tensor of another dtype is refused rather than cast, and a smaller value broadcasts via `expand`.
- **Missing overlap check** (`overlap_not_checked`). Writing `x[i] = x[0]` or `n[n[:2]] = 9` aliases the storage being written and must be refused via `_check_no_overlap`.
- **Version and return-value bookkeeping** (`version_not_raised`, `version_raised_before_the_checks`, `index_put_returns_none`). `_version` goes up by 1 only after all checks pass, and `index_put_` returns `self`.
- **Writing on the host** (`writes_on_the_host`). Looping over positions with `device.write` makes one host call per element instead of one `put` or `put_add` kernel call.

## Complexity

One `put` or `put_add` kernel call over the elements of `positions`, which has the shape of `x[index]`. Computing `positions` costs the same as the read in Indexing with Tensors (plus one download per bool mask). `value` is expanded as a stride-0 view and is never copied before the kernel runs.

## In the wild

**The backward pass of indexing is `index_put_` with `accumulate=True`.** When a forward pass reads `y = x[index]`, element `p` of `x` may feed several elements of `y`, so its gradient is the sum of the upstream gradients at all those positions. In `derivatives.yaml`, PyTorch allocates `grad.new_zeros_symint(...)` and passes `zeros_like_self` into `index_backward` (`torch/csrc/autograd/FunctionsManual.cpp`), which calls `at::_index_put_impl_(..., /*accumulate=*/true, /*unsafe=*/true)`. Without accumulation, repeated indices (such as repeated token ids in an embedding lookup) would silently lose all but one gradient term.

**Two paths inside `_index_put_impl_`.** In `aten/src/ATen/native/TensorAdvancedIndexing.cpp`, `_index_put_impl_` handles both `x[index] = value` (reached through `THPVariable_setitem` in `torch/csrc/autograd/python_variable_indexing.cpp`) and `Tensor.index_put_`. When `accumulate` is false, PyTorch runs its general indexed elementwise kernel (`aten/src/ATen/native/cpu/IndexKernel.cpp`). When `accumulate` is true, parallel writes to the same cell would race, so PyTorch switches to an accumulating path that protects updates (for example with atomic additions on parallel backends).

**What PyTorch promises for duplicate indices.** The official documentation for `torch.Tensor.index_put_` states: "If `accumulate` is `False`, the behavior is undefined if `indices` contain duplicate elements." That matches the contract of your `put` kernel: any value written to a repeated cell is valid, because a parallel kernel cannot guarantee write order.
