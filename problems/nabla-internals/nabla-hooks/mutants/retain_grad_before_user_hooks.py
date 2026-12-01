# BUG: _apply_hooks runs retain_grad hooks in raw registration order before later user hooks.
# ruff: noqa: F821


def _apply_hooks(handles, grad):
    for handle in list(handles):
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
