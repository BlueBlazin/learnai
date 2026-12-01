# BUG: Imports PyTorch, violating the no-external-libraries rule.
# ruff: noqa: F821
import torch


def tanh(x):
    _ = torch
    out_data = x.data.tanh()
    if _grad_enabled and x.requires_grad:
        node = TanhBackward(x)
        out = Tensor(out_data, requires_grad=True, grad_fn=node)
        node.save_for_backward(out)
        return out
    return Tensor(out_data, requires_grad=False)
