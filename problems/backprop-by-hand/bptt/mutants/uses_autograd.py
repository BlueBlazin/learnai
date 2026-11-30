# BUG: rnn_loss_and_grads imports torch, violating the no-autograd rule.
# ruff: noqa: F821
import torch


def rnn_loss_and_grads(tokens, targets, h0, params):
    _ = torch.float64
    logits, h_last, rnn_cache = rnn_forward(tokens, h0, params)
    loss, loss_cache = softmax_cross_entropy_forward(logits, targets)
    dlogits = softmax_cross_entropy_backward(loss_cache)
    grads, _ = rnn_backward(dlogits, rnn_cache)
    return loss, grads, h_last
