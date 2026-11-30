## The idea

An out-of-place operator has freedom that an in-place one does not. It picks the dtype it computes in, it picks the broadcast shape, and it allocates a destination that nothing else can see. In place, all three are given: the dtype, the shape, and the cells of the tensor on the left. The work of `_inplace_op` is to check that the operation fits into what is given, and then to call the same kernel with the same record in two roles.

The invariant: an in-place operation changes cells and one counter. The record of the tensor, the dtype of the storage, and the object the caller holds are the same before and after, and when the operation is refused the cells and the counter are too. That is why every check sits above the kernel call, and the count below it.

The kernel needs no change. `binary` reads `a[i]` and `b[i]` and then stores `dst[i]`, one index at a time, so a destination that is the same record as `a` is read before it is overwritten. The overlap checks of the previous lesson exist for the cases where that argument fails: a destination whose elements share cells, and a `b` that lives in cells the walk has already written.

## Reference solution (Python)

```python
def _inplace_op(op, t, other):
    dtype = result_type(t, other)
    if op == "div" and not dtype.is_floating_point:
        dtype = float32
    if dtype.category > t.dtype.category:
        raise RuntimeError(...)
    if op == "sub" and (t.dtype is bool or result_type(other) is bool):
        raise RuntimeError(...)
    if t.dtype is bool and op == "add":
        op = "logical_or"
    if isinstance(other, Tensor):
        device = _common_device(t, other)
        if broadcast_shapes(t.shape, other.shape) != t.shape:
            raise RuntimeError(...)
        _check_no_partial_overlap(t, other)
        other = other.to(t.dtype)
    else:
        device = t._storage.device
        other = tensor(other, dtype=t.dtype, device=device)
    _check_no_internal_overlap(t)
    device.binary(op, t._operand(), t._operand(), other.expand(t.shape)._operand())
    t._storage._version += 1
    return t
```

`dtype` is used for one comparison and then dropped: the kernel computes in `t.dtype`. The partial overlap check gets `other` before the cast, because a cast makes a copy in fresh cells and would hide the overlap. `result_type(other)` with one argument gives the dtype of a tensor and the dtype a Python number would have.

```python
def fill_(self, value):
    if isinstance(value, Tensor):
        if value.ndim != 0:
            raise RuntimeError(...)
        value = value.item()
    self._storage.device.fill(self._operand(), value)
    self._storage._version += 1
    return self

def copy_(self, src):
    device = _common_device(self, src)
    _check_no_internal_overlap(self)
    _check_no_partial_overlap(self, src)
    device.copy(self._operand(), src.expand(self.shape)._operand())
    self._storage._version += 1
    return self
```

`copy_` needs no shape test of its own: `expand` raises for a `src` that does not fit. In `__setitem__` the two replaced lines are `return target.copy_(value)` and `return target.fill_(value)`. The view `target` shares the storage of `self`, so the count they raise is the count of `self`.

## Common mistakes

- **`+=` that rebinds** (`iadd_rebinds`). Without `__iadd__`, or with one that returns `self + other`, the name gets a new tensor. `x += 1` then looks right when `x` is printed and is wrong for every view and every other holder of the old tensor.
- **No test of the result type** (`cast_not_checked`). The operand is cast to the dtype of `t` anyway, so nothing fails: `int_tensor.add_(1.5)` adds 1.
- **Division like the others** (`div_rule_forgotten`). `result_type` of two integers is int64, which passes the test. The quotient is a float and has nowhere to go.
- **`sub_` with a bool** (`bool_sub_allowed`), and **`add_` on a bool tensor as arithmetic** (`bool_add_stores_two`). The second stores 2 in a cell that must hold 0 or 1. It reads back as `True` and shows only after a cast to int64.
- **Broadcasting both operands** (`destination_broadcast`). `broadcast_tensors(t, other)` expands a small destination with stride 0, and the kernel then adds into each cell several times.
- **A missing check** (`expanded_write_allowed`, `partial_overlap_not_checked`, `copy_checks_missing`). `v[1:].add_(v[:-1])` returns running sums.
- **A check too many** (`fill_refuses_expanded`). `fill_` on an expanded tensor is allowed.
- **The cast rule applied to `copy_`** (`copy_applies_cast_rule`). `copy_` converts, as `to(dtype)` does.
- **The version in the wrong place** (`version_only_for_owner`, `fill_version_not_raised`, `setitem_counts_twice`). The count belongs to the storage and goes up once per operation, also through a view.
- **A temporary** (`inplace_through_a_temporary`). Computing `t + other` and copying it back gives the right values and allocates the tensor that an in-place operation exists to avoid.

## Complexity

One kernel call of $O(n)$ over the destination, no new cells, plus one `copy` and $n$ cells when a tensor operand has to be cast. The checks read the records only.

## In the wild

Put `_inplace_op` beside `TensorIteratorBase` in `aten/src/ATen/TensorIterator.cpp`, which PyTorch's `add_` reaches with the tensor itself passed as the output.

- **The cast rule, the same.** `compute_types` asks `canCast(common_dtype_, op.current_dtype)` for each output and raises "result type ... can't be cast to the desired output type ...". `canCast` in `c10/core/ScalarType.h` refuses float to integral, and non-bool to bool, with a comment that treats bool as "a distinct category".
- **The shape rule, the same.** The message "output with shape ... doesn't match the broadcast shape ..." comes from the same file: an output that already exists is never resized by broadcasting.
- **The operand, different.** On the CPU, `compute_types` gives an output whose dtype is not the common dtype a temporary of the common dtype, the kernel computes into that, and `cast_outputs` copies it back. A comment there reads "TODO: reuse temporaries when possible (e.g. for inplace operations)". `dyad` casts the operand to the destination's dtype and computes there, which needs no temporary for the result and costs the last bit of a float32 one.
- **`fill_`.** `fill_out` in `aten/src/ATen/native/Fill.cpp` builds its iterator with `set_check_mem_overlap(false)` and the comment "Fill is idempotent, so overlap is okay".
- **Assignment.** `copy_to` in `aten/src/ATen/TensorIndexing.h` is your two lines: a scalar goes to `dst.fill_(src)` and a tensor to `copy_`, after `slicePrefix1sSize` has dropped the value's leading axes of size 1.
- **The version.** The count is not raised inside the kernels. Wrapper code generated by `tools/autograd/gen_inplace_or_view_type.py` calls `increment_version` (`torch/csrc/autograd/VariableTypeUtils.h`) on the tensor an in-place operation wrote to.
