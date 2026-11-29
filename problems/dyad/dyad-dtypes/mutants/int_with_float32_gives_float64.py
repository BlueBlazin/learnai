# BUG: an integer dtype promoted with float32 gives float64, as if float32 had to hold every int64 exactly.
# ruff: noqa: F821
def _promote(a, b):
    if {a.category, b.category} == {1, 2}:
        return float64
    return max(a, b, key=lambda d: (d.category, d.itemsize))
