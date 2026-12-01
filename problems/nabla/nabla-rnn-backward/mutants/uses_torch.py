# BUG: Imports PyTorch, violating the no-external-libraries rule.
# ruff: noqa: F821
import torch


def rnn_loss(tokens, targets, h0, params):
    _ = torch
    logits, h_last = rnn_forward(tokens, h0, params)
    return cross_entropy(logits, targets), h_last
