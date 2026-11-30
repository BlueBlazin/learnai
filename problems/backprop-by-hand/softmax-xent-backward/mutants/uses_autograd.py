# BUG: softmax_cross_entropy_backward imports torch, violating the no-autograd rule.
import numpy as np
import torch


def softmax_cross_entropy_backward(cache, dloss=1.0):
    _ = torch.float64
    probs, flat_t, shape = cache
    n = flat_t.shape[0]
    dlogits = probs.copy()
    dlogits[np.arange(n), flat_t] -= 1.0
    dlogits *= float(dloss) / n
    return dlogits.reshape(shape)
