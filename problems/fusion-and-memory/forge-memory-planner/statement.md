After this lesson, `forge` packs all runtime activation buffers from `compute_liveness` into a single pre-allocated, 256-byte-aligned static arena using OpenXLA's decreasing-size best-fit interval offset allocator (`GlobalDecreasingSizeBestFitHeap`), and verifies that no two concurrently live buffers overlap in memory.

## What is already in your file

Your file includes `LiveInterval`, `compute_liveness`, `peak_live_bytes`, `build_fused_plan`, and the given dataclass `ArenaPlan(total_bytes, offsets, align=256, naive_bytes=0)`.

Search the file for `# ---- Lesson 140: forge-memory-planner` to find `ArenaPlan` and your four stubs (`align_up`, `intervals_overlap`, `plan_arena`, and `verify_arena_plan`).

## Mental model

Dynamic `malloc`/`free` inside a tight GPU inference loop adds allocator overhead and non-deterministic fragmentation. Static ML compilers solve this ahead of time by placing every activation buffer at a fixed byte offset inside one flat arena buffer.

Three ideas make static arena planning both safe and compact:

1. **Alignment and minimum slot size.** GPU storage bindings require offsets aligned to a hardware boundary (`align = 256` bytes in WebGPU, CUDA, and Metal). Each buffer reserves a slot of `slot_size = align_up(max(iv.nbytes, 4), align)` bytes, guaranteeing a positive aligned slot even for empty or tiny tensors.
2. **Closed-interval interference.** Two buffers `a` and `b` interfere if their closed liveness intervals `[a.birth, a.death]` and `[b.birth, b.death]` share at least one step (`a.birth <= b.death and b.birth <= a.death`). Non-interfering buffers may reuse the exact same arena bytes; interfering buffers must occupy disjoint half-open byte ranges `[offset, offset + slot_size)`.
3. **Decreasing-size best-fit placement.** Placing buffers in chronological order fragments the arena: a small long-lived buffer can sit between two large short-lived buffers and block a slightly larger later buffer from reusing the freed space. Sorting buffers by descending `slot_size` first locks the largest tensors cleanly onto the floor of the arena, and placing each buffer into the smallest free gap that fits it packs small temporaries into the spaces left behind.

![Static workspace arena packing of six activation buffers across execution steps t = 0..5. Switch between Best-fit arena and Naive bump, then toggle 64 B vs 256 B alignment to see which buffers share floor offset 0 and how much hardware alignment adds to the peak.](interactive:arena-planner)

> [!CHECK Consider four buffers with `align = 256`: `small_0` (`[0, 3]`, 256 B), `big_0` (`[0, 1]`, 1024 B), `small_1` (`[1, 4]`, 256 B), and `big_1` (`[2, 3]`, 1280 B). Why does chronological placement use 2816 B while decreasing-size placement uses only 1792 B?]
> Chronological order places `small_0` at `0..256`, `big_0` at `256..1280`, and `small_1` at `1280..1536`. When `big_0` dies, its 1024 B hole is too small for `big_1` (1280 B), forcing `big_1` to `1536..2816`. Placing `big_1` (`0..1280`) and `big_0` (`0..1024`) first lets them share offset `0`, with `small_0` at `1280..1536` and `small_1` at `1536..1792` (1792 B total).

## Specification

```python
@dataclass(frozen=True)
class ArenaPlan:
    total_bytes: int
    offsets: dict[str, int]
    align: int = 256
    naive_bytes: int = 0

def align_up(nbytes: int, align: int = 256) -> int: ...

def intervals_overlap(a: LiveInterval, b: LiveInterval) -> bool: ...

def plan_arena(liveness: list[LiveInterval], align: int = 256) -> ArenaPlan: ...

def verify_arena_plan(liveness: list[LiveInterval], plan: ArenaPlan) -> bool: ...
```

### `align_up(nbytes, align=256)`

- Raises `ValueError` if `nbytes < 0` or `align <= 0`.
- Returns `0` when `nbytes == 0`.
- Otherwise returns the smallest multiple of `align` that is at least `nbytes`: `((nbytes + align - 1) // align) * align`.

### `intervals_overlap(a, b)`

- Returns `True` if and only if the closed intervals `[a.birth, a.death]` and `[b.birth, b.death]` intersect: `a.birth <= b.death and b.birth <= a.death`.

### `plan_arena(liveness, align=256)`

- Does not mutate `liveness`.
- Computes each buffer's aligned slot size as `size[iv.name] = align_up(max(iv.nbytes, 4), align)` and `naive_bytes = sum(size.values())`.
- For an empty `liveness` list, returns `ArenaPlan(total_bytes=0, offsets={}, align=align, naive_bytes=0)`.
- Sorts buffers by descending aligned slot size (breaking ties by longer lifetime `-(iv.death - iv.birth)`, then earlier `iv.birth`, then `iv.name`).
- For each buffer `iv` in that order:
  1. Collects the occupied byte ranges `[off, off + sz)` of all already-placed buffers `other` with `intervals_overlap(iv, other)`, sorted by start offset, and merges touching or overlapping ranges.
  2. Scans the free gaps between merged busy ranges starting from offset `0`. Picks the start offset of the smallest gap `>= size[iv.name]` (best-fit), or the end of the last busy range if no internal gap fits.
  3. Records `offsets[iv.name] = chosen_offset`.
- Sets `total_bytes = max((offsets[iv.name] + size[iv.name] for iv in liveness), default=0)` and returns `ArenaPlan(total_bytes=total_bytes, offsets=offsets, align=align, naive_bytes=naive_bytes)`.

### `verify_arena_plan(liveness, plan)`

- Returns `True` if and only if every buffer in `liveness` satisfies all four checks:
  1. `iv.name` is present in `plan.offsets`.
  2. Its offset `off = plan.offsets[iv.name]` is non-negative and aligned (`off >= 0` and `off % plan.align == 0`).
  3. Its aligned byte range `[off, off + sz)` with `sz = align_up(max(iv.nbytes, 4), plan.align)` fits inside `[0, plan.total_bytes]`.
  4. For every pair of distinct intervals `a` and `b` with `intervals_overlap(a, b)`, their byte ranges `[s_a, e_a)` and `[s_b, e_b)` are disjoint (`not (s_a < e_b and s_b < e_a)`).

## Example

Consider four activation intervals with `align = 256`:

- `x`: `[0, 0]`, `100 B` -> aligned slot `256 B`
- `h1`: `[0, 2]`, `512 B` -> aligned slot `512 B`
- `h2`: `[1, 2]`, `200 B` -> aligned slot `256 B`
- `out`: `[2, 3]`, `300 B` -> aligned slot `512 B`

`naive_bytes` without reuse is `256 + 512 + 256 + 512 = 1536`.

Decreasing-size best-fit placement processes `h1`, `out`, `h2`, `x`:

1. `h1` (`[0, 2]`, 512 B): placed at offset `0` (`[0, 512)`).
2. `out` (`[2, 3]`, 512 B): overlaps `h1` at step 2 -> placed at `512` (`[512, 1024)`).
3. `h2` (`[1, 2]`, 256 B): overlaps `h1` and `out` -> busy `[0, 1024)` -> placed at `1024` (`[1024, 1280)`).
4. `x` (`[0, 0]`, 256 B): overlaps only `h1` (`[0, 512)`) -> reuses offset `512` (`[512, 768)`).

`plan_arena` achieves `total_bytes = 1280` (matching the exact aligned peak at step 2) and `verify_arena_plan` returns `True`.

## Constraints

- None of the functions may mutate `liveness` or `plan`.
- `align_up` must raise `ValueError` for `nbytes < 0` or `align <= 0`.
- `plan_arena` is judged by invariants (alignment, bounds, coverage, zero overlap on interfering intervals) and tight `total_bytes` cost bounds rather than arbitrary tie-broken offsets.
- Cost checks require `total_bytes <= 2048` on a 6-step 1024 B sequential chain (`naive_bytes = 6144`) and `total_bytes <= 1792` on the fragmentation example (`naive_bytes = 2816`).

## Why this matters

OpenXLA's `GlobalDecreasingSizeBestFitHeap` (`xla/service/heap_simulator/heap_simulator.h`) uses this exact descending-size best-fit strategy to pack thousands of TPU and GPU activation tensors into a single static buffer, often reducing peak memory by 5x to 15x compared to naive bump allocation. In `forge-arena-runtime`, `ArenaPlan.total_bytes` sizes the single WebGPU storage arena buffer and `ArenaPlan.offsets` supplies the element offset of every intermediate tensor.
