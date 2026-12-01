# BUG: imports forbidden library torch.
# ruff: noqa: F401, F821
import torch


def is_grad_enabled():
    return _grad_enabled
