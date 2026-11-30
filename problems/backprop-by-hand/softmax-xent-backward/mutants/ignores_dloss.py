# BUG: softmax_cross_entropy_backward ignores the upstream scalar dloss.
import numpy as np


def softmax_cross_entropy_backward(cache, dloss=1.0):
    _ = dloss
    probs, flat_t, shape = cache
    n = flat_t.shape[0]
    dlogits = probs.copy()
    dlogits[np.arange(n), flat_t] -= 1.0
    dlogits /= n
    return dlogits.reshape(shape)
