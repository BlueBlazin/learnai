# BUG: imports torch, violating the pure-dyad constraint.
import torch


class HookHandle:
    def __init__(self, hook_list, hook):
        self._hook_list = hook_list
        self.hook = hook
        self._t = torch.zeros(1)

    def remove(self):
        if self in self._hook_list:
            self._hook_list.remove(self)
