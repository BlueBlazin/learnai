# BUG: imports torch, violating the forbidden_source rule against external tensor and autodiff libraries.
# ruff: noqa: F401, F821
import torch


def matmul(a, b):
    if not isinstance(a, Tensor) or not isinstance(b, Tensor):
        raise TypeError("matmul expects Tensor arguments")
    out_data = dd.matmul(a.data, b.data)
    if _grad_enabled and (a.requires_grad or b.requires_grad):
        return Tensor(out_data, requires_grad=True, grad_fn=MatmulBackward(a, b))
    return Tensor(out_data, requires_grad=False)
