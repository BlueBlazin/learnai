# BUG: _mask_op returns NotImplemented for every operand that is not a tensor, so `mask & True` and `3 | x` raise TypeError where PyTorch returns a tensor.
# ruff: noqa: F821
def _mask_op(op, a, b):
    operands = (a,) if op == "logical_not" else (a, b)
    if not all(isinstance(x, Tensor) for x in operands):
        return NotImplemented
    dtype = result_type(*operands)
    if dtype.is_floating_point:
        if op == "logical_not":
            raise TypeError(
                "~ (operator.invert) is only implemented on integer and Boolean-type tensors"
            )
        raise NotImplementedError(f"{_BITWISE[op]} is not implemented for {dtype.name}")
    if dtype is int64:
        op = _BITWISE[op]
    return _unary_op(op, a) if len(operands) == 1 else _binary_op(op, a, b)
