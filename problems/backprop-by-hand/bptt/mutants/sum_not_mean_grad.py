# BUG: rnn_loss_and_grads computes mean loss but passes summed (unnormalized) dlogits to rnn_backward.
# ruff: noqa: F821
import numpy as np


def rnn_loss_and_grads(tokens, targets, h0, params):
    logits, h_last, rnn_cache = rnn_forward(tokens, h0, params)
    loss, loss_cache = softmax_cross_entropy_forward(logits, targets)
    n_positions = float(np.asarray(targets).size)
    dlogits = softmax_cross_entropy_backward(loss_cache, dloss=n_positions)
    grads, _ = rnn_backward(dlogits, rnn_cache)
    return loss, grads, h_last
