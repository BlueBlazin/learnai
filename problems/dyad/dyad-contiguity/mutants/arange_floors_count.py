# BUG: arange has floor((end - start) / step) elements, so the last one is missing when step does not divide the span.
# ruff: noqa: F821
import math


def arange(start, end=None, step=1, dtype=None, device=None):
    if end is None:
        start, end = 0, start
    if step == 0:
        raise RuntimeError("step must be nonzero")
    if (end - start) * step < 0:
        raise RuntimeError("upper bound and lower bound inconsistent with step sign")
    count = max(math.floor((end - start) / step), 0)
    if dtype is None:
        whole = all(isinstance(value, int) for value in (start, end, step))
        dtype = int64 if whole else float32
    return tensor([start + i * step for i in range(count)], dtype=dtype, device=device)
