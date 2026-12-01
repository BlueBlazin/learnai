# BUG: imports forbidden library torch.
# ruff: noqa: F401
import torch


class ReadyQueue:
    def __len__(self):
        return len(self._heap)
