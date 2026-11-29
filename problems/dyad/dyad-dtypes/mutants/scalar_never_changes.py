# BUG: a Python scalar never changes the result when a tensor is present, so an int64 tensor with 2.5 stays int64.
# ruff: noqa: F821
def result_type(*operands):
    groups = [None, None, None]
    for operand in operands:
        if isinstance(operand, Tensor):
            group, dtype = (0 if operand.ndim > 0 else 1), operand.dtype
        else:
            group, dtype = 2, _scalar_dtype(operand)
        groups[group] = dtype if groups[group] is None else _promote(groups[group], dtype)
    result = None
    for dtype in groups[:2]:
        if dtype is None:
            continue
        if result is None or dtype.category > result.category:
            result = dtype
    if result is None:
        result = groups[2]
    return result
