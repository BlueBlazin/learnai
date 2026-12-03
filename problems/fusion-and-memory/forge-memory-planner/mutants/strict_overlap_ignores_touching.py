# BUG: intervals_overlap uses strict inequalities (<) instead of <=, missing overlap when a.death == b.birth.
# ruff: noqa: F821


def intervals_overlap(a: LiveInterval, b: LiveInterval) -> bool:
    return a.birth < b.death and b.birth < a.death
