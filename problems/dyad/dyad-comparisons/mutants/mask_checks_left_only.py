# BUG: _mask_op checks only its first operand, so `b | i` with a bool tensor b and an int64 tensor i returns a result.
# ruff: noqa: F821
def _mask_op(op, a, b):
    if not (isinstance(a, Tensor) and a.dtype is bool):
        raise RuntimeError("dyad supports &, |, ^ and ~ on bool tensors only")
    return _unary_op(op, a) if op == "logical_not" else _binary_op(op, a, b)
