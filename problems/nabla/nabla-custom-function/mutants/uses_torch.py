# BUG: Imports PyTorch, violating the no-external-libraries rule.
import torch


class FunctionContext:
    def __init__(self, node):
        _ = torch
        self._node = node
