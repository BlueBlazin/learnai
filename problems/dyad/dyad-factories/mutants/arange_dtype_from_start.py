# BUG: arange takes its dtype from start alone, so arange(0, 5, 2.0) is int64 and its float step is lost.
# ruff: noqa: F821
import math


def arange(start, end=None, step=None, dtype=None, device=None):
    if end is None:
        if step is not None:
            raise TypeError("arange() received an invalid combination of arguments: step needs end")
        start, end = 0, start
    if step is None:
        step = 1
    if dtype is bool:
        raise NotImplementedError("\"arange_cpu\" not implemented for 'Bool'")
    if step == 0:
        raise RuntimeError("step must be nonzero")
    if (end - start) * step < 0:
        raise RuntimeError("upper bound and lower bound inconsistent with step sign")
    whole = all(isinstance(value, int) for value in (start, end, step))
    count = -((start - end) // step) if whole else math.ceil((end - start) / step)
    if dtype is None:
        dtype = int64 if isinstance(start, int) else float32
    if dtype is int64:
        start, step = int(start), int(step)
    return tensor([start + i * step for i in range(count)], dtype=dtype, device=device)
