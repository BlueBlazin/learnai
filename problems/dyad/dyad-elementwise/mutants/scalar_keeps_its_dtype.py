# BUG: a Python number becomes a tensor of its own dtype instead of the dtype the operation computes in, so 0.1 is rounded to float32 before it meets a float64 tensor.
# ruff: noqa: F821
def _binary_op(op, a, b):
    if not all(isinstance(x, (Tensor, int, float)) for x in (a, b)):
        return NotImplemented
    dtype = out_dtype = result_type(a, b)
    if op in _COMPARISONS:
        raise NotImplementedError  # dyad-comparisons
    if op in _LOGICAL:
        raise NotImplementedError  # dyad-comparisons
    elif op == "div" and not dtype.is_floating_point:
        dtype = out_dtype = float32  # true division of integers gives the default float
    elif op == "sub" and any(_is_bool(x) for x in (a, b)):
        raise NotImplementedError(
            "Subtraction, the `-` operator, with a bool tensor is not supported. If you are "
            "trying to invert a mask, use the `~` or `logical_not()` operator instead."
        )
    elif op == "pow" and dtype is bool and isinstance(b, Tensor):
        raise NotImplementedError(
            "pow is not implemented for a bool base with a bool tensor exponent"
        )
    elif op == "add" and dtype is bool:
        op = "logical_or"  # bool + bool stays bool
    device = _common_device(*[x for x in (a, b) if isinstance(x, Tensor)])
    a, b = (
        x.to(dtype) if isinstance(x, Tensor) else tensor(x, device=device)
        for x in (a, b)
    )
    a, b = broadcast_tensors(a, b)
    out = zeros(a.shape, dtype=out_dtype, device=device)
    device.binary(op, out._operand(), a._operand(), b._operand())
    return out
