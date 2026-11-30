# BUG: the batch axes are not broadcast: the result takes the batch shape of the operand with more axes, and the other operand is expanded to it only when it has no batch axes at all; (5, 1, 2, 3) @ (4, 3, 6) is refused.
# ruff: noqa: F821
import math


def matmul(input, other):
    _check_tensor(input, "matmul(): argument 'input'")
    _check_tensor(other, "matmul(): argument 'other'")
    device = _common_device(input, other)
    if input.ndim == 0 or other.ndim == 0:
        raise RuntimeError("both arguments to matmul need to be at least 1D")
    if input.dtype is not other.dtype:
        raise RuntimeError("matmul: expected both tensors to have the same dtype")
    if input.dtype is bool:
        raise NotImplementedError("matmul is not implemented for bool tensors")
    a = input.unsqueeze(0) if input.ndim == 1 else input
    b = other.unsqueeze(-1) if other.ndim == 1 else other
    (n, m), (m2, p) = a.shape[-2:], b.shape[-2:]
    if m != m2:
        raise RuntimeError(f"mat1 and mat2 shapes cannot be multiplied ({n}x{m} and {m2}x{p})")
    batch = a.shape[:-2] if a.ndim >= b.ndim else b.shape[:-2]
    if a.ndim > 2 and b.ndim > 2 and a.shape[:-2] != b.shape[:-2]:
        raise RuntimeError("batch shapes differ")
    count = math.prod(batch)
    a = a.expand(*batch, n, m).reshape(count, n, m)
    b = b.expand(*batch, m, p).reshape(count, m, p)
    shape = batch + ((n,) if input.ndim > 1 else ()) + ((p,) if other.ndim > 1 else ())
    out = zeros(shape, dtype=input.dtype, device=device)
    device.matmul(out.view(count, n, p)._operand(), a._operand(), b._operand())
    return out
