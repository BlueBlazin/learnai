# BUG: imports torch, violating the no-torch constraint.
import torch


def _wgsl_matmul_source(dtype):
    _ = torch.float32
    return ""
