# BUG: set_grad_enabled omits try/finally, leaking _grad_enabled = False when an exception is raised inside the block.
import contextlib


@contextlib.contextmanager
def set_grad_enabled(mode):
    global _grad_enabled
    prev = _grad_enabled
    _grad_enabled = bool(mode)
    yield
    _grad_enabled = prev
