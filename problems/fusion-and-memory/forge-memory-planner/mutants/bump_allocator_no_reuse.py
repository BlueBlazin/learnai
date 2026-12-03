# BUG: plan_arena allocates every buffer sequentially without reusing freed slots (total_bytes equals naive_bytes).
# ruff: noqa: F821


def plan_arena(liveness: list[LiveInterval], align: int = 256) -> ArenaPlan:
    offsets: dict[str, int] = {}
    cursor = 0
    for iv in liveness:
        sz = align_up(max(iv.nbytes, 4), align)
        offsets[iv.name] = cursor
        cursor += sz
    return ArenaPlan(total_bytes=cursor, offsets=offsets, align=align, naive_bytes=cursor)
