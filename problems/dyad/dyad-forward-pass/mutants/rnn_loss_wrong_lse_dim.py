# BUG: rnn_language_model_loss takes logsumexp over the time axis (dim=1) instead of the vocabulary axis (dim=2).
# ruff: noqa: F821


def rnn_language_model_loss(embedding, W, U, b, V, c, tokens, targets, h0):
    logits = rnn_language_model_logits(embedding, W, U, b, V, c, tokens, h0)
    log_probs = logits - logits.logsumexp(1, keepdim=True)
    picked = log_probs.gather(2, targets.unsqueeze(2))
    return -picked.mean()
