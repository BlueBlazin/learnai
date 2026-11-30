# BUG: the front end loops over the batch and calls the kernel once per matrix, where one call on (B, n, m) @ (B, m, p) views does every batch.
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
    batch = broadcast_shapes(a.shape[:-2], b.shape[:-2])
    count = math.prod(batch)
    a = a.expand(*batch, n, m).reshape(count, n, m)
    b = b.expand(*batch, m, p).reshape(count, m, p)
    shape = batch + ((n,) if input.ndim > 1 else ()) + ((p,) if other.ndim > 1 else ())
    out = zeros(shape, dtype=input.dtype, device=device)
    whole = out.view(count, n, p)
    for t in range(count):
        device.matmul(whole[t : t + 1]._operand(), a[t : t + 1]._operand(), b[t : t + 1]._operand())
    return out
