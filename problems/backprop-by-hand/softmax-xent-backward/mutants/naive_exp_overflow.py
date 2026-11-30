# BUG: softmax and log_softmax exponentiate raw logits without subtracting the row max, overflowing at z = 1000.
import numpy as np


def softmax(logits):
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim < 1 or z.shape[-1] == 0:
        raise ValueError(f"logits must have ndim >= 1 and non-empty last axis, got {z.shape}")
    ex = np.exp(z)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def log_softmax(logits):
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim < 1 or z.shape[-1] == 0:
        raise ValueError(f"logits must have ndim >= 1 and non-empty last axis, got {z.shape}")
    return z - np.log(np.sum(np.exp(z), axis=-1, keepdims=True))
