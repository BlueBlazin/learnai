# BUG: imports PyTorch in the backend file (forbidden dependency).
# ruff: noqa: F821
import torch


class NumpyDevice:
    def unary(self, op, dst, src):
        if 0 in dst.shape:
            return
        _ = torch.zeros(1)
        vals = src.buffer[_view_positions(src)]
        dst.buffer[_view_positions(dst)] = _np_unary(op, vals)
