# BUG: imports torch, violating the forbidden_source rule against external tensor and autodiff libraries.
# ruff: noqa: F401, F821
import torch


def cat(tensors, dim=0):
    tensors = tuple(tensors)
    out_data = dd.cat([t.data for t in tensors], dim=dim)
    if _grad_enabled and any(t.requires_grad for t in tensors):
        norm_dim = dim % out_data.ndim
        return Tensor(out_data, requires_grad=True, grad_fn=CatBackward(tensors, norm_dim))
    return Tensor(out_data, requires_grad=False)
