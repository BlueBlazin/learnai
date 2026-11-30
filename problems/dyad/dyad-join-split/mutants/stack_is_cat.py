# BUG: stack joins along an existing axis as cat does and adds no axis, so two tensors of shape (2, 3) give (4, 3) and not (2, 2, 3).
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
    dim = _normalize_dim(dim, first.ndim + 1)
    return cat(tensors, min(dim, max(first.ndim - 1, 0)))
