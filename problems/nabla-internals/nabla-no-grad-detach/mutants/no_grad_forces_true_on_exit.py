# BUG: no_grad unconditionally sets _grad_enabled = True on exit, breaking nested no_grad blocks.
import contextlib


@contextlib.contextmanager
def no_grad():
    global _grad_enabled
    _grad_enabled = False
    try:
        yield
    finally:
        _grad_enabled = True
