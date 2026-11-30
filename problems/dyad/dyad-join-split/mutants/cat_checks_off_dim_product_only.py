# BUG: cat compares only the product of off-dim sizes instead of comparing each non-dim axis individually, so (2, 6, 3) and (3, 4, 3) join along dim 2 where PyTorch raises RuntimeError.
# ruff: noqa: F821
import math


def cat(tensors, dim=0):
    _check_tensor_list(tensors, "cat(): argument 'tensors'")
    if not _is_int(dim):
        raise TypeError(f"cat(): argument 'dim' must be int, not {type(dim).__name__}")
    if not tensors:
        raise ValueError("cat(): expected a non-empty list of Tensors")
    for position, t in enumerate(tensors):
        if t.ndim == 0:
            raise RuntimeError(
                f"zero-dimensional tensor (at position {position}) cannot be concatenated"
            )
    device = _common_device(*tensors)
    dtype = result_type(*tensors)
    parts = [t for t in tensors if t.shape != (0,)]
    if not parts:
        return zeros(0, dtype=dtype, device=device)
    first = parts[0]
    dim = _normalize_dim(dim, first.ndim)
    base_prod = math.prod(s for d, s in enumerate(first.shape) if d != dim)
    for position, t in enumerate(parts):
        if t.ndim != first.ndim:
            raise RuntimeError(
                f"Tensors must have same number of dimensions: got {first.ndim} and {t.ndim}"
            )
        if math.prod(s for d, s in enumerate(t.shape) if d != dim) != base_prod:
            raise RuntimeError("Sizes of tensors must match except in the joined dimension")
    shape = list(first.shape)
    shape[dim] = sum(t.shape[dim] for t in parts)
    out = zeros(shape, dtype=dtype, device=device)
    start = 0
    for t in parts:
        stop = start + t.shape[dim]
        piece = out[(slice(None),) * dim + (slice(start, stop),)]
        src = t.reshape(piece.shape) if t.shape != piece.shape else t
        device.copy(piece._operand(), src._operand())
        start = stop
    return out
