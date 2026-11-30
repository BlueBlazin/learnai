# BUG: arange adds step until it reaches end, and the rounding errors of the sum change the count: arange(0, 1, 0.1) gets 11 elements.
# ruff: noqa: F821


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
    values, value = [], start
    while value < end if step > 0 else value > end:
        values.append(value)
        value += step
    if dtype is None:
        dtype = int64 if whole else float32
    return tensor(values, dtype=dtype, device=device)
