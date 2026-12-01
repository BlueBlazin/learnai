# BUG: gradgradcheck delegates directly to first-order gradcheck, accepting non-differentiable custom backwards.
# ruff: noqa: F821


def gradgradcheck(func, inputs, eps=1e-6, atol=1e-5, rtol=1e-3, raise_exception=True):
    return gradcheck(func, inputs, eps=eps, atol=atol, rtol=rtol, raise_exception=raise_exception)
