# BUG: imports torch to compute sigmoid instead of implementing it in NumPy.
import numpy as np
import torch


def sigmoid(x):
    return torch.sigmoid(torch.tensor(np.asarray(x, dtype=np.float64), dtype=torch.float64)).numpy()
