# BUG: exp, log, sqrt, and tanh cast an int64 or bool tensor to float64 instead of float32, the default float.
# ruff: noqa: F821
def _unary_op(op, t, floating=False):
    if floating and not t.dtype.is_floating_point:
        t = t.to(float64)
    device = t._storage.device
    out = zeros(t.shape, dtype=t.dtype, device=device)
    device.unary(op, out._operand(), t._operand())
    return out
