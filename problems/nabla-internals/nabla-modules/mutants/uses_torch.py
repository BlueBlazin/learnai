# BUG: imports torch, violating the pure-dyad constraint.
# ruff: noqa: F821
import torch


class Parameter(Tensor):
    def __init__(self, data, requires_grad=True):
        self._t = torch.zeros(1)
        raw = data.data if isinstance(data, Tensor) else data
        super().__init__(raw, requires_grad=requires_grad)
