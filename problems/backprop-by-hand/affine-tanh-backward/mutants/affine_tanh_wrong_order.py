# BUG: affine_tanh_backward applies affine_backward before tanh_backward.
# ruff: noqa: F821


def affine_tanh_backward(dh, cache):
    aff_cache, act_cache = cache
    dx, dW, db = affine_backward(dh, aff_cache)
    return tanh_backward(dx, act_cache), dW, db
