# BUG: _check_inplace fails to refuse in-place writes on leaves that require grad.


def _check_inplace(t):
    return None
