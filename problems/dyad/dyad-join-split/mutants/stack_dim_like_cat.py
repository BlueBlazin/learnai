# BUG: stack checks and wraps dim against the axes of the inputs and not against the axes of the result, so the new axis cannot go last and a negative dim lands one place too early.
# ruff: noqa: F821
def stack(tensors, dim=0):
    _check_tensor_list(tensors, "stack(): argument 'tensors'")
    if not tensors:
        raise RuntimeError("stack expects a non-empty TensorList")
    first = tensors[0]
    for position, t in enumerate(tensors):
        if t.shape != first.shape:
            raise RuntimeError(
                f"stack expects each tensor to be equal size, but got {list(first.shape)} at "
                f"entry 0 and {list(t.shape)} at entry {position}"
            )
    dim = _normalize_dim(dim, first.ndim)
    return cat([t.unsqueeze(dim) for t in tensors], dim)
