# BUG: imports PyTorch in the backend file (forbidden dependency).
# ruff: noqa: F821
import torch


class NumpyDevice:
    def allocate(self, n, dtype):
        _ = torch.zeros(1)
        return np.zeros(n, dtype=_NP_DTYPE[dtype])
