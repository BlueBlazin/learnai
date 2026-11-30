# BUG: log_softmax computes log(softmax(logits)), underflowing to -inf on wide logit gaps like [0, -1000].
# ruff: noqa: F821
import numpy as np


def log_softmax(logits):
    return np.log(softmax(logits))
