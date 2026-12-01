# BUG: _apply_hooks runs user hooks in reverse registration order instead of FIFO.
# ruff: noqa: F821


def _apply_hooks(handles, grad):
    snapshot = list(handles)
    user_hooks = [h for h in snapshot if not getattr(h.hook, "_is_retain_grad", False)]
    retain_hooks = [h for h in snapshot if getattr(h.hook, "_is_retain_grad", False)]
    for handle in list(reversed(user_hooks)) + retain_hooks:
        updated = handle.hook(grad)
        if updated is not None:
            if not isinstance(updated, Tensor):
                raise TypeError("backward hook must return Tensor or None")
            if updated.shape != grad.shape:
                raise RuntimeError("shape mismatch")
            if updated.dtype != grad.dtype:
                raise RuntimeError("dtype mismatch")
            grad = updated
    return grad
