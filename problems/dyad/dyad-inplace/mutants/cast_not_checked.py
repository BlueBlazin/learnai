# BUG: the result type is never compared with the dtype of the tensor, so an int64 tensor takes add_(1.5): the 1.5 is cast to 1 and added, where PyTorch raises.
# ruff: noqa: F821
def _inplace_op(op, t, other):
    dtype = result_type(t, other)
    if op == "div" and not dtype.is_floating_point and not t.dtype.is_floating_point:
        raise RuntimeError(
            f"result type float32 can't be cast to the desired output type {t.dtype.name}"
        )
    if op == "sub" and (t.dtype is bool or result_type(other) is bool):
        raise RuntimeError("Subtraction, the `-` operator, with a bool tensor is not supported.")
    if t.dtype is bool and op == "add":
        op = "logical_or"
    if isinstance(other, Tensor):
        device = _common_device(t, other)
        if broadcast_shapes(t.shape, other.shape) != t.shape:
            raise RuntimeError(f"output with shape {list(t.shape)} doesn't match the broadcast shape")
        _check_no_partial_overlap(t, other)
    else:
        device = t._storage.device
        other = tensor(other, dtype=t.dtype, device=device)
    _check_no_internal_overlap(t)
    if dtype is t.dtype or dtype.category > t.dtype.category:
        other = other.to(t.dtype).expand(t.shape)
        device.binary(op, t._operand(), t._operand(), other._operand())
    else:
        device.copy(t._operand(), _binary_op(op, t, other)._operand())
    t._storage._version += 1
    return t
