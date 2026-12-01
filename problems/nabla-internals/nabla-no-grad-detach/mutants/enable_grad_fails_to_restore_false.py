# BUG: enable_grad leaves _grad_enabled = True on exit instead of restoring False inside an outer no_grad.
import contextlib


@contextlib.contextmanager
def enable_grad():
    global _grad_enabled
    _grad_enabled = True
    yield
