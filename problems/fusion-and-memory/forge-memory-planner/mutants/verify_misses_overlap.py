# BUG: verify_arena_plan checks bounds and alignment but skips pairwise overlap detection.
# ruff: noqa: F821


def verify_arena_plan(liveness: list[LiveInterval], plan: ArenaPlan) -> bool:
    for iv in liveness:
        if iv.name not in plan.offsets:
            return False
        off = plan.offsets[iv.name]
        sz = align_up(max(iv.nbytes, 4), plan.align)
        if off < 0 or off % plan.align != 0 or off + sz > plan.total_bytes:
            return False
    return True
