# BUG: verify_arena_plan skips checking that every buffer offset is aligned to plan.align.
# ruff: noqa: F821


def verify_arena_plan(liveness: list[LiveInterval], plan: ArenaPlan) -> bool:
    ranges: list[tuple[LiveInterval, int, int]] = []
    for iv in liveness:
        if iv.name not in plan.offsets:
            return False
        off = plan.offsets[iv.name]
        sz = align_up(max(iv.nbytes, 4), plan.align)
        if off < 0 or off + sz > plan.total_bytes:
            return False
        ranges.append((iv, off, off + sz))
    for i in range(len(ranges)):
        iv_a, s_a, e_a = ranges[i]
        for j in range(i + 1, len(ranges)):
            iv_b, s_b, e_b = ranges[j]
            if intervals_overlap(iv_a, iv_b) and s_a < e_b and s_b < e_a:
                return False
    return True
