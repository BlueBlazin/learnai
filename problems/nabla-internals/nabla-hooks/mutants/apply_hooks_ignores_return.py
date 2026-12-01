# BUG: _apply_hooks runs hooks for side effects but discards non-None return values.


def _apply_hooks(handles, grad):
    snapshot = list(handles)
    ordered = [h for h in snapshot if not getattr(h.hook, "_is_retain_grad", False)] + [
        h for h in snapshot if getattr(h.hook, "_is_retain_grad", False)
    ]
    for handle in ordered:
        handle.hook(grad)
    return grad
