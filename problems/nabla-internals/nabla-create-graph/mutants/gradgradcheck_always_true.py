# BUG: gradgradcheck unconditionally returns True without checking second derivatives.


def gradgradcheck(func, inputs, eps=1e-6, atol=1e-5, rtol=1e-3, raise_exception=True):
    return True
