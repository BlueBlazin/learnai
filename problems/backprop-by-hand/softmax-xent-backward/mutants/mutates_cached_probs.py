# BUG: softmax_cross_entropy_backward mutates cached probs in place, corrupting repeated backward calls.
import numpy as np


def softmax_cross_entropy_backward(cache, dloss=1.0):
    probs, flat_t, shape = cache
    n = flat_t.shape[0]
    probs[np.arange(n), flat_t] -= 1.0
    probs *= float(dloss) / n
    return probs.reshape(shape)
