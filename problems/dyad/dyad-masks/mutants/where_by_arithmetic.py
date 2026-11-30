# BUG: where is computed as condition * input + (1 - condition) * other in the result dtype: an inf or a nan in the element that is not taken turns the result into nan.
# ruff: noqa: F821
def where(condition, input, other):
    if condition.dtype is not bool:
        raise RuntimeError("where expected condition to be a boolean tensor")
    dtype = result_type(input, other)
    for x in (input, other):
        if not isinstance(x, Tensor):
            _check_number(x, dtype)
    device = _common_device(condition, *[x for x in (input, other) if isinstance(x, Tensor)])
    input, other = (
        x.to(dtype) if isinstance(x, Tensor) else tensor(x, dtype=dtype, device=device)
        for x in (input, other)
    )
    if dtype is bool:
        return (condition & input) | (~condition & other)
    return condition.to(dtype) * input + condition.logical_not().to(dtype) * other
