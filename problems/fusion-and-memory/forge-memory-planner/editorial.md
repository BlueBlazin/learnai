## The idea

Static arena memory planning solves the dynamic storage allocation (DSA) problem: given each buffer's closed lifetime `[birth, death]` and aligned byte size, assign each buffer a fixed offset inside a single contiguous arena so that no two concurrently live buffers overlap in bytes and the total arena size `max(offset + size)` is as small as possible.

Exact optimal DSA is NP-hard (equivalent to minimum-height strip packing with fixed horizontal positions). In practice, **decreasing-size best-fit** (`GlobalDecreasingSizeBestFitHeap` in OpenXLA) gets within a few percent of the theoretical peak live-byte lower bound on real neural network graphs:

1. **Align up with a 4-byte floor.** Every slot size is `align_up(max(iv.nbytes, 4), align)`, ensuring offsets remain multiples of `align` (256 B) and no buffer occupies a degenerate zero-byte slice.
2. **Sort by descending size.** Large buffers are hardest to fit into fragmented gaps. Placing them first anchors them near offset `0` where non-overlapping large buffers cleanly reuse the same base slots.
3. **Merge busy ranges and choose best-fit.** For each buffer `iv`, only already-placed buffers whose lifetimes intersect `[iv.birth, iv.death]` constrain its offset. Merging their occupied byte intervals yields a sorted list of disjoint busy segments; the spaces between them are the candidate free gaps. Selecting the smallest gap that fits `size` preserves larger gaps for medium-sized buffers placed later.

## Reference solution (Python)

```python
def align_up(nbytes: int, align: int = 256) -> int:
    if nbytes < 0 or align <= 0:
        raise ValueError(f"invalid align_up({nbytes}, {align})")
    if nbytes == 0:
        return 0
    return ((nbytes + align - 1) // align) * align


def intervals_overlap(a: LiveInterval, b: LiveInterval) -> bool:
    return a.birth <= b.death and b.birth <= a.death


def plan_arena(liveness: list[LiveInterval], align: int = 256) -> ArenaPlan:
    sizes = {iv.name: align_up(max(iv.nbytes, 4), align) for iv in liveness}
    naive_bytes = sum(sizes.values())
    ordered = sorted(
        liveness,
        key=lambda iv: (-sizes[iv.name], -(iv.death - iv.birth), iv.birth, iv.name),
    )

    placed: list[tuple[LiveInterval, int, int]] = []
    offsets: dict[str, int] = {}

    for iv in ordered:
        size = sizes[iv.name]
        busy = sorted(
            (off, off + sz)
            for other, off, sz in placed
            if intervals_overlap(iv, other)
        )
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
    return ArenaPlan(
        total_bytes=total_bytes,
        offsets=offsets,
        align=align,
        naive_bytes=naive_bytes,
    )
```

`verify_arena_plan` independently checks membership, non-negative aligned offsets, arena bounds (`off + sz <= plan.total_bytes`), and pairwise disjointness for every interfering pair of intervals.

## Common mistakes

- **Bump allocation without reuse** (`bump_allocator_no_reuse`): assigns every buffer a fresh sequential offset, leaving `total_bytes == naive_bytes` and failing the cost bounds on sequential chains.
- **Strict inequality in `intervals_overlap`** (`strict_overlap_ignores_touching`): checks `a.birth < b.death and b.birth < a.death`, allowing a kernel's dying input and newly written output at the same step to overwrite each other.
- **Skipping alignment in `align_up`** (`no_alignment`): returns unaligned byte sizes, producing offsets that violate GPU `256`-byte storage binding alignment.
- **Omitting descending-size sorting** (`chronological_no_size_sort`): places buffers in chronological order, trapping large later tensors outside small holes left by earlier tensors and inflating peak arena size.
- **Skipping overlap detection in `verify_arena_plan`** (`verify_misses_overlap`): accepts corrupted plans where concurrently live buffers share memory addresses.
- **Skipping offset alignment check in `verify_arena_plan`** (`verify_ignores_alignment`): accepts unaligned offsets that would fail WebGPU or CUDA buffer binding validation.

## Complexity

Let $N$ be the number of activation buffers in `liveness`. Sorting takes $O(N \log N)$. For each buffer, scanning previously placed buffers and sorting busy ranges takes $O(N \log N)$, giving $O(N^2 \log N)$ worst-case time and $O(N)$ space. `verify_arena_plan` checks all pairs in $O(N^2)$ time and $O(N)$ space.

## In the wild

OpenXLA implements this algorithm in `GlobalDecreasingSizeBestFitHeap` (`xla/service/heap_simulator/heap_simulator.h` and `xla/service/heap_simulator/heap_simulator.cc`). To scale to graphs with tens of thousands of buffers, OpenXLA accelerates the busy-range query with a `BufferIntervalTree` (an augmented interval tree over execution time steps) that retrieves overlapping placed buffers in $O(\log N + k)$ time instead of scanning all $N$ placed buffers.

**The same.** Both `forge` and OpenXLA sort live intervals by descending aligned byte size, find occupied byte ranges across interfering lifetimes, and assign each buffer to the best-fit aligned free gap in a single static arena.

**Different.** OpenXLA supports multiple memory spaces (HBM vs. on-chip SRAM/VMem), asynchronous copy lifecycles, sliced allocations, and an interval tree for sub-quadratic queries, whereas `forge` uses a direct list scan over one unified activation arena.
