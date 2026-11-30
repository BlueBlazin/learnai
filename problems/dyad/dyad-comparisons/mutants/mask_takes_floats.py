# BUG: _mask_op does not refuse floats, so `f & g` on float tensors returns the logical answer as a bool tensor where PyTorch raises.
# ruff: noqa: F821
def _mask_op(op, a, b):
    operands = (a,) if op == "logical_not" else (a, b)
    if not all(isinstance(x, (Tensor, int, float)) for x in operands):
        return NotImplemented
    dtype = result_type(*operands)
    if dtype is int64:
        op = _BITWISE[op]
    return _unary_op(op, a) if len(operands) == 1 else _binary_op(op, a, b)
