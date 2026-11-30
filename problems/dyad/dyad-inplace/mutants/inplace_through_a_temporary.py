# BUG: the result is always computed out of place into a new tensor and then copied into the tensor: the values are right, but a result is allocated and two kernels run where one binary call into the tensor's own cells is asked for.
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
        if broadcast_shapes(t.shape, other.shape) != t.shape:
            raise RuntimeError(
                f"output with shape {list(t.shape)} doesn't match the broadcast shape "
                f"{list(broadcast_shapes(t.shape, other.shape))}"
            )
        _check_no_partial_overlap(t, other)
    else:
        device = t._storage.device
        other = tensor(other, dtype=t.dtype, device=device)
    _check_no_internal_overlap(t)
    result = zeros(t.shape, dtype=dtype, device=device)
    left, right = t.to(dtype), other.to(dtype).expand(t.shape)
    device.binary(op, result._operand(), left._operand(), right._operand())
    device.copy(t._operand(), result._operand())
    t._storage._version += 1
    return t
