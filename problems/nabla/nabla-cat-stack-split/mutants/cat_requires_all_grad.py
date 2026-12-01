# BUG: cat attaches CatBackward only when all inputs have requires_grad=True instead of when any input requires grad.
# ruff: noqa: F821


def cat(tensors, dim=0):
    tensors = tuple(tensors)
    out_data = dd.cat([t.data for t in tensors], dim=dim)
    if _grad_enabled and all(t.requires_grad for t in tensors):
        norm_dim = dim % out_data.ndim
        return Tensor(out_data, requires_grad=True, grad_fn=CatBackward(tensors, norm_dim))
    return Tensor(out_data, requires_grad=False)
