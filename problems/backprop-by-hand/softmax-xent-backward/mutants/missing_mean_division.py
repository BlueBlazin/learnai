# BUG: softmax_cross_entropy_backward omits dividing by N (mean in forward, sum in backward).
import numpy as np


def softmax_cross_entropy_backward(cache, dloss=1.0):
    probs, flat_t, shape = cache
    n = flat_t.shape[0]
    dlogits = probs.copy()
    dlogits[np.arange(n), flat_t] -= 1.0
    dlogits *= float(dloss)
    return dlogits.reshape(shape)
