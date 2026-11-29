# BUG: a Python float counts as float64 and is promoted with the tensors, so a float scalar widens a float32 tensor.
# ruff: noqa: F821
def result_type(*operands):
    result = None
    for operand in operands:
        if isinstance(operand, Tensor):
            dtype = operand.dtype
        else:
            dtype = _scalar_dtype(operand)
            dtype = float64 if dtype is float32 else dtype
        result = dtype if result is None else _promote(result, dtype)
    return result
