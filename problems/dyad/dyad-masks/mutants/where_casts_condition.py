# BUG: a condition that is not bool is cast to bool and used, where PyTorch and the statement raise RuntimeError.
# ruff: noqa: F821

def where(condition, input, other):
    condition = condition.to(bool)
    dtype = result_type(input, other)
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
