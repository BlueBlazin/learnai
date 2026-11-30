# BUG: the result has the dtype of `input` instead of result_type(input, other), so where(c, an int64 tensor, 2.5) truncates 2.5 to 2.
# ruff: noqa: F821
def where(condition, input, other):
    if condition.dtype is not bool:
        raise RuntimeError(
            "where expected condition to be a boolean tensor, but got a tensor with dtype "
            f"{condition.dtype.name}"
        )
    dtype = input.dtype if isinstance(input, Tensor) else result_type(input, other)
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
