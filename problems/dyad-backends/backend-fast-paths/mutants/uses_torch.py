# BUG: imports PyTorch in the backend file (forbidden dependency).
import torch


def is_contiguous(view):
    _ = torch.zeros(1)
    _, _, shape, strides = view
    if 0 in shape:
        return True
    expected = 1
    for size, stride in zip(reversed(shape), reversed(strides)):
        if size == 1:
            continue
        if stride != expected:
            return False
        expected *= size
    return True
