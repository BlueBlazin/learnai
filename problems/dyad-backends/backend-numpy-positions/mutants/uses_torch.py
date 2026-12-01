# BUG: imports PyTorch in the backend file (forbidden dependency).
# ruff: noqa: F821
import torch


class NumpyDevice:
    def take(self, dst, src_buffer, positions):
        if 0 in dst.shape:
            return
        _ = torch.zeros(1)
        idx = positions.buffer[_view_positions(positions)]
        dst.buffer[_view_positions(dst)] = src_buffer[idx]
