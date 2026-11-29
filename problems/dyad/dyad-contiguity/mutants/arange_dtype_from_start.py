# BUG: arange takes its dtype from start alone, so arange(0, 5, 2.0) and arange(1, 2.5, 0.5) are int64.
# ruff: noqa: F821
import math


def arange(start, end=None, step=1, dtype=None, device=None):
    if end is None:
        start, end = 0, start
    if step == 0:
        raise RuntimeError("step must be nonzero")
    if (end - start) * step < 0:
        raise RuntimeError("upper bound and lower bound inconsistent with step sign")
    count = max(math.ceil((end - start) / step), 0)
    if dtype is None:
        whole = isinstance(start, int)
        dtype = int64 if whole else float32
    return tensor([start + i * step for i in range(count)], dtype=dtype, device=device)
