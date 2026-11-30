# BUG: the inner sizes are not compared: (n, m) @ (m2, p) with m != m2 is handed to the kernel, which pairs the m columns of a with the first m rows of b and returns numbers (or runs off a buffer) where PyTorch raises RuntimeError.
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
    # the inner sizes are not compared
    batch = broadcast_shapes(a.shape[:-2], b.shape[:-2])
    count = math.prod(batch)
    a = a.expand(*batch, n, m).reshape(count, n, m)
    b = b.expand(*batch, m2, p).reshape(count, m2, p)
    shape = batch + ((n,) if input.ndim > 1 else ()) + ((p,) if other.ndim > 1 else ())
    out = zeros(shape, dtype=input.dtype, device=device)
    device.matmul(out.view(count, n, p)._operand(), a._operand(), b._operand())
    return out
