# BUG: _mask_op accepts bool tensors only, so `mask & True` and `False | mask` raise RuntimeError where PyTorch returns a bool tensor.
# ruff: noqa: F821
def _mask_op(op, a, b):
    if not all(isinstance(x, Tensor) and x.dtype is bool for x in (a, b)):
        raise RuntimeError("dyad supports &, |, ^ and ~ on bool tensors only")
    return _unary_op(op, a) if op == "logical_not" else _binary_op(op, a, b)
