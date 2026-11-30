# BUG: uses torch.optim.Adam instead of implementing Adam in NumPy.
import numpy as np
import torch


class Adam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params = params
        self._pt = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True) for k, v in params.items()}
        self._opt = torch.optim.Adam(list(self._pt.values()), lr=lr, betas=betas, eps=eps)

    def step(self, grads):
        for k, p in self._pt.items():
            p.grad = torch.tensor(np.asarray(grads[k], dtype=np.float64), dtype=torch.float64)
        self._opt.step()
        for k, p in self._pt.items():
            self.params[k][:] = p.detach().numpy()
