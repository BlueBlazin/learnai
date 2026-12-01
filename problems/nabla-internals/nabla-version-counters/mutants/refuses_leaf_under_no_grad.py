# BUG: _check_inplace ignores _grad_enabled and refuses leaf in-place writes even inside no_grad().


def _check_inplace(t):
    if t.is_leaf and t.requires_grad:
        raise RuntimeError(
            "a leaf Variable that requires grad is being used in an in-place operation."
        )
