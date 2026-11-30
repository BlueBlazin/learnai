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
    else:
        device = t._storage.device
        other = tensor(other, dtype=t.dtype, device=device)
    _check_no_internal_overlap(t)
    if dtype is t.dtype:
        other = other.to(dtype).expand(t.shape)
        device.binary(op, t._operand(), t._operand(), other._operand())
    else:
        device.copy(t._operand(), _binary_op(op, t, other)._operand())
    t._storage._version += 1
    return t
```

Once the checks have passed, `dtype` is either the dtype of `t` or float64 over a float32 `t`: no other pair gets through the comparison of categories. In the first case the kernel computes in the cells of `t`. In the second those cells are too narrow for the intermediate values, so the result is computed where `_binary_op` computes it and one `copy` casts it down. The partial overlap check gets `other` before any cast, because a cast makes a copy in fresh cells and would hide the overlap. `result_type(other)` with one argument gives the dtype of a tensor and the dtype a Python number would have.

```python
def fill_(self, value):
    if isinstance(value, Tensor):
        if value.ndim != 0:
            raise RuntimeError(...)
        _check_no_internal_overlap(self)
        value = value.item()
        if self.dtype is int64:
            _check_number(value, int64)
    else:
        _check_number(value, self.dtype)
    self._storage.device.fill(self._operand(), value)
    self._storage._version += 1
    return self

def copy_(self, src):
    if not isinstance(src, Tensor):
        src = tensor(src, dtype=result_type(src), device=self._storage.device)
    device = _common_device(self, src)
    _check_no_internal_overlap(self)
    _check_no_partial_overlap(self, src)
    device.copy(self._operand(), src.expand(self.shape)._operand())
    self._storage._version += 1
    return self
```

`copy_` needs no shape test of its own: `expand` raises for a `src` that does not fit. `fill_` hands a number to the given `_check_number`, which refuses what PyTorch refuses: a nan or an infinity into int64, and a finite float beyond float32. One line of `copy_` goes beyond what the tests ask, to follow PyTorch: it takes a Python number as the 0-d tensor it would make.

```python
def _copy_to(dst, src):
    if src.shape == dst.shape:
        return dst.copy_(src)
    if src.ndim == 0:
        return dst.fill_(src)
    while src.ndim > 0 and src.shape[0] == 1:
        src = src[0]
    return dst.copy_(src.expand(dst.shape))
```

In `__setitem__` the two replaced lines are `return _copy_to(target, value)` and `return target.fill_(value)`. The view `target` shares the storage of `self`, so the count they raise is the count of `self`.

`_copy_to` is why `x[:] = x[0]` works and `x.copy_(x[0])` does not. `copy_` is handed `x[0]`, a block of four cells inside the block of `x`, and refuses. Assignment hands `copy_` the view `x[0].expand(3, 4)`, with strides `(0, 1)`, which is not dense, and the check lets it through as too hard. Here the result is right in any order of the loop, because row 0 is only ever overwritten with itself. For `y.mT[:] = y[0]` on a square `y` it is not: for `y = arange(9.0).view(3, 3)` PyTorch 2.15 leaves all zeros and `dyad` leaves `[[0, 0, 0], [1, 0, 0], [2, 2, 0]]`, and a copy of the value made first would give neither.

## Common mistakes

- **`+=` that rebinds** (`iadd_rebinds`). Without `__iadd__`, or with one that returns `self + other`, the name gets a new tensor. `x += 1` then looks right when `x` is printed and is wrong for every view and every other holder of the old tensor.
- **No test of the result type** (`cast_not_checked`). The operand is cast to the dtype of `t` anyway, so nothing fails: `int_tensor.add_(1.5)` adds 1.
- **Division like the others** (`div_rule_forgotten`). `result_type` of two integers is int64, which passes the test. The quotient is a float and has nowhere to go.
- **`sub_` with a bool** (`bool_sub_allowed`), and **`add_` on a bool tensor as arithmetic** (`bool_add_stores_two`). The second stores 2 in a cell that must hold 0 or 1. It reads back as `True` and shows only after a cast to int64.
- **Broadcasting both operands** (`destination_broadcast`). `broadcast_tensors(t, other)` expands a small destination with stride 0, and the kernel then adds into each cell several times.
- **A missing check** (`expanded_write_allowed`, `partial_overlap_not_checked`, `copy_checks_missing`, `fill_with_a_tensor_unchecked`). `v[1:].add_(v[:-1])` returns running sums.
- **A check too many** (`fill_refuses_expanded`). `fill_` with a number on an expanded tensor is allowed.
- **The check after the broadcast** (`copy_checks_the_expanded_source`). Expanding `src` first and checking the result turns every stretched source into "too hard", and `v.copy_(v[2])` runs. Only assignment expands first.
- **Assignment as a plain `copy_`** (`assignment_is_plain_copy`, `assignment_keeps_leading_ones`). `x[index].copy_(value)` refuses `x[:] = x[0]` and a value of shape `(1, 4)` for a row, both of which PyTorch accepts.
- **A float64 operand cast first** (`wider_operand_cast_first`). Casting `other` to float32 and adding in place rounds twice. PyTorch rounds once. On random values between -3 and 3 the two differ in the last bit for about one element in three.
- **The cast rule applied to `copy_`** (`copy_applies_cast_rule`). `copy_` converts, as `to(dtype)` does.
- **The version in the wrong place** (`version_only_for_owner`, `fill_version_not_raised`, `setitem_counts_twice`). The count belongs to the storage and goes up once per operation, also through a view.
- **A temporary** (`inplace_through_a_temporary`). Computing `t + other` and copying it back gives the right values and allocates the tensor that an in-place operation exists to avoid.

## Complexity

One kernel call of $O(n)$ over the destination, no new cells, plus one `copy` and $n$ cells when a tensor operand has to be cast. The checks read the records only.

## In the wild

Put `_inplace_op` beside `TensorIteratorBase` in `aten/src/ATen/TensorIterator.cpp`, which PyTorch's `add_` reaches with the tensor itself passed as the output.

- **The cast rule, the same.** `compute_types` asks `canCast(common_dtype_, op.current_dtype)` for each output and raises "result type ... can't be cast to the desired output type ...". `canCast` in `c10/core/ScalarType.h` refuses float to integral, and non-bool to bool, with a comment that treats bool as "a distinct category".
- **The shape rule, the same.** The message "output with shape ... doesn't match the broadcast shape ..." comes from the same file: an output that already exists is never resized by broadcasting.
- **The wider result, the same idea.** On the CPU, `compute_types` gives an output whose dtype is not the common dtype a temporary of the common dtype, the kernel computes into that, and `cast_outputs` copies it back with `copy_`. Your `_binary_op` result and the `copy` that follows are that temporary. Among the four dtypes of `dyad`, float64 into float32 is the only pair in which the common dtype is allowed and is not the dtype of the output.
- **`fill_`.** `fill_out` in `aten/src/ATen/native/Fill.cpp` builds its iterator with `set_check_mem_overlap(false)` and the comment "Fill is idempotent, so overlap is okay".
- **Assignment.** `copy_to` in `aten/src/ATen/TensorIndexing.h` has two overloads. The one for a scalar is `dst.fill_(src)`. The one for a tensor is your `_copy_to`, step for step: `dst.copy_(src)` for equal sizes, `dst.fill_(src)` for a 0-d source on the CPU, and otherwise `src.view(slicePrefix1sSize(...))`, `expand_inplace(dst, src_view, "setitem")`, and `dst.copy_` of the result. And `fill_` with a tensor, in `aten/src/ATen/native/Fill.cpp`, is `self.copy_(value)`, with the value cloned first when it is a view of `self`.
- **The version.** The count is not raised inside the kernels. Wrapper code generated by `tools/autograd/gen_inplace_or_view_type.py` calls `increment_version` (`torch/csrc/autograd/VariableTypeUtils.h`) on the tensor an in-place operation wrote to.
