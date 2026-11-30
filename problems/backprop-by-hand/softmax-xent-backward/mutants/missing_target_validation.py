# BUG: softmax_cross_entropy_forward omits target range and integer dtype validation.
# ruff: noqa: F821
import numpy as np


def softmax_cross_entropy_forward(logits, targets):
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim < 1 or z.shape[-1] == 0:
        raise ValueError(f"logits must have ndim >= 1 and non-empty last axis, got {z.shape}")
    t = np.asarray(targets, dtype=np.int64)
    if t.shape != z.shape[:-1] or t.size == 0:
        raise ValueError(f"expected non-empty targets of shape {z.shape[:-1]}, got {t.shape}")
    vocab = z.shape[-1]
    flat_z = z.reshape(-1, vocab)
    flat_t = t.reshape(-1)
    n = flat_t.shape[0]
    log_probs = log_softmax(flat_z)
    loss = float(-np.mean(log_probs[np.arange(n), flat_t]))
    probs = np.exp(log_probs)
    return loss, (probs, flat_t, z.shape)
