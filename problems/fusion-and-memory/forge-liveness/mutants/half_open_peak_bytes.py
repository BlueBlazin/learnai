# BUG: peak_live_bytes treats [birth, death] as half-open (birth <= t < death) instead of closed.
# ruff: noqa: F821


def peak_live_bytes(intervals: list[LiveInterval]) -> int:
    if not intervals:
        return 0
    max_step = max(iv.death for iv in intervals)
    peak = 0
    for t in range(max_step + 1):
        live = sum(iv.nbytes for iv in intervals if iv.birth <= t < iv.death)
        peak = max(peak, live)
    return peak
