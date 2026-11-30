# BUG: softmax_cross_entropy_backward divides by vocab size V instead of position count N.
import numpy as np


def softmax_cross_entropy_backward(cache, dloss=1.0):
    probs, flat_t, shape = cache
    n = flat_t.shape[0]
    vocab = probs.shape[1]
    dlogits = probs.copy()
    dlogits[np.arange(n), flat_t] -= 1.0
    dlogits *= float(dloss) / vocab
    return dlogits.reshape(shape)
