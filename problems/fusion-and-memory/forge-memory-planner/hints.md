Start with `align_up` and `intervals_overlap`. Validate `nbytes < 0 or align <= 0` with `ValueError`, handle `nbytes == 0 -> 0`, and compute `((nbytes + align - 1) // align) * align`. For closed intervals `[a.birth, a.death]` and `[b.birth, b.death]`, they overlap iff `a.birth <= b.death and b.birth <= a.death`.

---

In `plan_arena`, compute `sizes = {iv.name: align_up(max(iv.nbytes, 4), align) for iv in liveness}` and `naive_bytes = sum(sizes.values())`. Sort `liveness` by descending aligned size first: `(-sizes[iv.name], -(iv.death - iv.birth), iv.birth, iv.name)`.

---

When placing a buffer `iv`, collect all `(off, off + sz)` ranges from already-placed buffers `other` where `intervals_overlap(iv, other)` is `True`, sort them by start offset, and merge overlapping or adjacent ranges (`s <= merged[-1][1]`). Then walk `merged` with a `cursor = 0`: each free gap has size `gap = s - cursor`. Keep the smallest `gap >= size` (best-fit), and fall back to `cursor` after the loop if no gap fits.

---

In `verify_arena_plan`, loop over `liveness` to check membership in `plan.offsets`, `off >= 0`, `off % plan.align == 0`, and `off + sz <= plan.total_bytes` (using `sz = align_up(max(iv.nbytes, 4), plan.align)`). Then check every pair `(i, j)` with `i < j`: if `intervals_overlap(iv_a, iv_b)` and `s_a < e_b and s_b < e_a`, return `False`.
