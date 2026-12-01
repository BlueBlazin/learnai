# BUG: imports torch, violating the pure-dyad constraint.
import torch


class DualTensor:
    def __init__(self, primal, tangent):
        self._t = torch.zeros(1)
        self.primal = primal
        self.tangent = tangent
