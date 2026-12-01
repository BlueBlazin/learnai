# BUG: rnn_loss negates the cross-entropy loss, flipping the sign of both loss and gradients.
# ruff: noqa: F821


def rnn_loss(tokens, targets, h0, params):
    logits, h_last = rnn_forward(tokens, h0, params)
    return -cross_entropy(logits, targets), h_last
