# BUG: the two operands are broadcast against each other, as out of place, so a destination smaller than the broadcast shape is expanded with stride 0 and written several times instead of being refused.
# ruff: noqa: F821
def _inplace_op(op, t, other):
    dtype = result_type(t, other)
    if op == "sub" and (t.dtype is bool or result_type(other) is bool):
        raise NotImplementedError(
            "Subtraction, the `-` operator, with a bool tensor is not supported. If you are "
            "trying to invert a mask, use the `~` or `logical_not()` operator instead."
        )
    if op == "div" and not dtype.is_floating_point:
        dtype = float32
    if dtype.category > t.dtype.category:
        raise RuntimeError(
            f"result type {dtype.name} can't be cast to the desired output type {t.dtype.name}"
        )
    if t.dtype is bool and op == "add":
        op = "logical_or"
    if isinstance(other, Tensor):
        device = _common_device(t, other)
        _check_no_partial_overlap(t, other)
    else:
        device = t._storage.device
        other = tensor(other, dtype=t.dtype, device=device)
    _check_no_internal_overlap(t)
    if dtype is t.dtype:
        dst, other = broadcast_tensors(t, other.to(dtype))
        device.binary(op, dst._operand(), dst._operand(), other._operand())
    else:
        device.copy(t._operand(), _binary_op(op, t, other)._operand())
    t._storage._version += 1
    return t
