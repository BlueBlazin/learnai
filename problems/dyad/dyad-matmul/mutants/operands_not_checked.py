# BUG: matmul does not check that its operands are tensors, so `x.matmul(3)` fails with AttributeError on the first attribute it reads, where PyTorch raises TypeError.
# ruff: noqa: F821
def matmul(input, other):
    device = _common_device(input, other)
    if input.ndim == 0 or other.ndim == 0:
        raise RuntimeError(
            "both arguments to matmul need to be at least 1D, but they are "
            f"{input.ndim}D and {other.ndim}D"
        )
    if input.dtype is not other.dtype:
        raise RuntimeError(
            f"matmul: expected both tensors to have the same dtype, but got {input.dtype.name} "
            f"and {other.dtype.name}"
        )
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
    # The result is allocated with its final shape (no axis for a 1-D operand) and the
    # kernel writes through a 3-D view of it.
    shape = batch + ((n,) if input.ndim > 1 else ()) + ((p,) if other.ndim > 1 else ())
    out = zeros(shape, dtype=input.dtype, device=device)
    device.matmul(out.view(count, n, p)._operand(), a._operand(), b._operand())
    return out
