# BUG: _apply_hooks skips validating that a replacement gradient matches grad.dtype.
# ruff: noqa: F821


def _apply_hooks(handles, grad):
    snapshot = list(handles)
    ordered = [h for h in snapshot if not getattr(h.hook, "_is_retain_grad", False)] + [
        h for h in snapshot if getattr(h.hook, "_is_retain_grad", False)
    ]
    for handle in ordered:
        updated = handle.hook(grad)
        if updated is not None:
            if not isinstance(updated, Tensor):
                raise TypeError("backward hook must return Tensor or None")
            if updated.shape != grad.shape:
                raise RuntimeError("shape mismatch")
            grad = updated
    return grad
