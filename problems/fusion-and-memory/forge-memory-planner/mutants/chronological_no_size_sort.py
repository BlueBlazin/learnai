# BUG: plan_arena places buffers in input order without sorting by descending aligned size.
# ruff: noqa: F821


def plan_arena(liveness: list[LiveInterval], align: int = 256) -> ArenaPlan:
    sizes = {iv.name: align_up(max(iv.nbytes, 4), align) for iv in liveness}
    naive_bytes = sum(sizes.values())
    placed: list[tuple[LiveInterval, int, int]] = []
    offsets: dict[str, int] = {}

    for iv in liveness:
        size = sizes[iv.name]
        busy = sorted((off, off + sz) for other, off, sz in placed if intervals_overlap(iv, other))
        merged: list[tuple[int, int]] = []
        for s, e in busy:
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        best_off: int | None = None
        best_gap: int | None = None
        cursor = 0
        for s, e in merged:
            gap = s - cursor
            if gap >= size and (best_gap is None or gap < best_gap):
                best_gap = gap
                best_off = cursor
            cursor = max(cursor, e)
        if best_off is None:
            best_off = cursor
        offsets[iv.name] = best_off
        placed.append((iv, best_off, size))

    total_bytes = max((offsets[iv.name] + sizes[iv.name] for iv in liveness), default=0)
    return ArenaPlan(total_bytes=total_bytes, offsets=offsets, align=align, naive_bytes=naive_bytes)
