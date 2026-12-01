# BUG: imports forbidden library torch.
# ruff: noqa: F401
import torch


class Node:
    def release_variables(self):
        self._saved = ()
        self._freed = True
