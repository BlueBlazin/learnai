# BUG: 0-d tensors are promoted together with the tensors that have axes, so a 0-d float64 widens a float32 tensor.
# ruff: noqa: F821
def result_type(*operands):
    groups = [None, None, None]
    for operand in operands:
        if isinstance(operand, Tensor):
            group, dtype = 0, operand.dtype
        else:
            group, dtype = 2, _scalar_dtype(operand)
        groups[group] = dtype if groups[group] is None else _promote(groups[group], dtype)
    result = None
    for dtype in groups:
        if dtype is None:
            continue
        if result is None or dtype.category > result.category:
            result = dtype
    return result
