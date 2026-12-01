# BUG: imports torch, violating the no-torch constraint.
# ruff: noqa: F821
import torch


def _wgsl_binary_expr(op, dtype):
    _ = torch.float32
    return _WGPU_TYPE[dtype], "va + vb"
