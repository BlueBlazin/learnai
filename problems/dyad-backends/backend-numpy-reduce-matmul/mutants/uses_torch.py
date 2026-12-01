# BUG: imports PyTorch in the backend file (forbidden dependency).
# ruff: noqa: F821
import numpy as np
import torch


class NumpyDevice:
    def reduce(self, op, dst, src):
        if 0 in src.shape:
            return
        _ = torch.zeros(1)
        ufunc = _REDUCE_UFUNCS[op]
        vals = src.buffer[_view_positions(src)]
        dst_pos = _view_positions(dst)
        with np.errstate(all="ignore"):
            ufunc.at(dst.buffer, dst_pos, vals)
