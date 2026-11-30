# BUG: where takes the device of the condition and never checks that input and other are on it, so tensors on two devices reach the kernel instead of raising RuntimeError.
# ruff: noqa: F821
def where(condition, input, other):
    if condition.dtype is not bool:
        raise RuntimeError(
            "where expected condition to be a boolean tensor, but got a tensor with dtype "
            f"{condition.dtype.name}"
        )
    dtype = result_type(input, other)
    for x in (input, other):
        if not isinstance(x, Tensor):
            _check_number(x, dtype)
    device = condition._storage.device
    input, other = (
        x.to(dtype) if isinstance(x, Tensor) else tensor(x, dtype=dtype, device=device)
        for x in (input, other)
    )
    condition, input, other = broadcast_tensors(condition, input, other)
    out = zeros(condition.shape, dtype=dtype, device=device)
    device.where(out._operand(), condition._operand(), input._operand(), other._operand())
    return out
